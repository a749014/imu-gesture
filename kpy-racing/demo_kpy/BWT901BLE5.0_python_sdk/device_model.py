# coding:UTF-8
"""Reliable BLE transport for the WT9011DCL-BT50 (BWT901BLE5.0) sensor.

The public API is unchanged (DeviceModel / openDevice / closeDevice /
deviceData / get / set / sendData / readReg / writeReg), but the transport now
adds the reliability layer on top of bleak:

* configurable connect timeout and a bleak ``disconnected_callback``
* automatic reconnection with exponential backoff
* a silent-link watchdog: no notification for N seconds -> force reconnect
* serialized, retried GATT writes (``response`` mode selectable)
* parser buffer reset on every reconnect so 20-byte frames stay aligned
* counters (frames / disconnects / longest silence) for a packet-loss detector

All tunables live in ``ble_config.BleReliabilityConfig``.
"""

import asyncio
import logging
import time

import bleak

from ble_config import BleReliabilityConfig

LOGGER = logging.getLogger(__name__)

# 设备 UUID 常量 Device UUID constants
SERVICE_UUID = "0000ffe5-0000-1000-8000-00805f9a34fb"
NOTIFY_UUID = "0000ffe4-0000-1000-8000-00805f9a34fb"
WRITE_UUID = "0000ffe9-0000-1000-8000-00805f9a34fb"

# 单帧长度（0x55 0x61 / 0x55 0x71 都是 20 字节）
FRAME_LEN = 20


# 设备实例 Device instance
class DeviceModel:
    # region 属性 attribute
    # 设备名称 deviceName
    deviceName = "我的设备"

    # 设备数据字典 Device Data Dictionary
    deviceData = {}

    # 设备是否开启（用户期望的会话状态） Desired session state
    isOpen = False

    # 临时数组 Temporary array（拼装 20 字节帧）
    TempBytes = []

    # endregion

    def __init__(self, deviceName, BLEDevice, callback_method, config=None, frame_callback=None):
        """Create a device wrapper around one scanned ``BLEDevice``.

        Args:
            deviceName: Human readable name, kept for API compatibility.
            BLEDevice: Device returned by a bleak scan.
            callback_method: Called as ``callback_method(self)`` after every
                parsed 0x55 0x61 frame (official SDK behaviour).
            config: Optional ``BleReliabilityConfig``; defaults to the values
                in ``ble_config`` (same behaviour as the official SDK).
            frame_callback: Optional ``frame_callback(self, frame_type, values)``
                called for every parsed frame (0x61 / 0x3A / 0x51). Used by the
                transport layer to publish one unified sample per frame.

        Returns:
            None

        Example:
            >>> device = DeviceModel("MyBle5.0", ble_device, updateData)
        """
        LOGGER.debug("Initialize device model")
        # 设备名称（自定义） Device Name
        self.deviceName = deviceName
        self.BLEDevice = BLEDevice
        self.callback_method = callback_method
        self.frame_callback = frame_callback
        self.config = config or BleReliabilityConfig()

        self.client = None
        self.writer_characteristic = None
        self.notify_characteristic = None
        self.isOpen = False
        self.deviceData = {}
        self.mtu_size = None

        # 每个实例独立缓冲，避免多设备共用同一个列表 Per-instance buffer
        self.TempBytes = []

        # 异步监督状态 Supervision state
        self._loop = None
        self._stop_event = None
        self._disconnected_event = None
        self._write_lock = None
        self._poll_task = None
        self._watchdog_task = None
        self._session_connected = False
        self._last_data_time = None

        # 链路统计，供后续丢包检测使用 Link statistics
        self.stats = {
            "connect_success": 0,
            "connect_failure": 0,
            "disconnects": 0,
            "forced_reconnects": 0,
            "frames": 0,
            "bytes": 0,
            "longest_silence_s": 0.0,
            "last_frame_wall_time": None,
        }

    # region 获取设备数据 Obtain device data
    # 设置设备数据 Set device data
    def set(self, key, value):
        # 将设备数据存到键值 Saving device data to key values
        self.deviceData[key] = value

    # 获得设备数据 Obtain device data
    def get(self, key):
        # 从键值中获取数据，没有则返回None Obtaining data from key values
        if key in self.deviceData:
            return self.deviceData[key]
        else:
            return None

    # 删除设备数据 Delete device data
    def remove(self, key):
        # 删除设备键值
        del self.deviceData[key]

    # endregion

    # 打开设备 open Device
    async def openDevice(self):
        """Connect, subscribe and supervise the link until it is closed.

        This coroutine owns the whole session: it reconnects with exponential
        backoff while ``config.auto_reconnect`` is true, and returns only after
        ``closeDevice()`` is called (or the task is cancelled). Connection
        failures are retried instead of raised.

        Args:
            None

        Returns:
            None

        Example:
            >>> await device.openDevice()   # runs until closed / Ctrl+C
        """
        if self.isOpen:
            LOGGER.warning("openDevice() already running, ignored / 会话已存在")
            return

        self.isOpen = True
        self._loop = asyncio.get_running_loop()
        self._stop_event = asyncio.Event()
        self._disconnected_event = asyncio.Event()
        self._write_lock = asyncio.Lock()
        self.TempBytes.clear()

        attempt = 0
        delay = self.config.reconnect_delay_initial
        try:
            while self.isOpen:
                self._session_connected = False
                try:
                    await self._connect_and_serve()
                except asyncio.CancelledError:
                    raise
                except Exception as ex:  # 连接或服务发现失败 connect/setup failure
                    self.stats["connect_failure"] += 1
                    LOGGER.warning("连接失败 / connect failed: %r", ex)

                if not self.isOpen or not self.config.auto_reconnect:
                    break

                if self._session_connected:
                    # 链路曾经建立过：先立即重连，连续失败才进退避
                    attempt = 0
                    delay = self.config.reconnect_delay_initial

                attempt += 1
                limit = self.config.max_reconnect_attempts
                if limit and attempt > limit:
                    LOGGER.error("重连次数已达上限 (%d)，停止 / reconnect limit reached", limit)
                    break

                LOGGER.info("第 %d 次重连，%.1fs 后开始 / reconnect #%d in %.1fs",
                            attempt, delay, attempt, delay)
                if await self._sleep_or_stop(delay):
                    break
                delay = min(delay * self.config.reconnect_delay_multiplier,
                            self.config.reconnect_delay_max)
        finally:
            self.isOpen = False
            self.client = None
            self.writer_characteristic = None
            self.notify_characteristic = None
            self.TempBytes.clear()
            LOGGER.info("设备会话结束 / device session ended")

    async def _connect_and_serve(self):
        """Run one connect -> subscribe -> serve cycle.

        Raises:
            Exception: when the connection cannot be established or the
            expected characteristics are missing; the caller retries.

        Returns:
            None, after the link dropped or a stop was requested.
        """
        client = bleak.BleakClient(
            self.BLEDevice,
            disconnected_callback=self._on_disconnected,
            timeout=self.config.connect_timeout,
        )
        self.client = client
        self._disconnected_event.clear()

        try:
            # 建立连接 connect (raises on timeout / device not found)
            await client.connect()
            self._session_connected = True
            self.stats["connect_success"] += 1
            self._last_data_time = time.monotonic()
            LOGGER.info("已连接 / connected to %s", self.deviceName)

            self._resolve_characteristics(client)
            if self.notify_characteristic is None:
                raise RuntimeError("notify characteristic 0xFFE4 not found")

            self.mtu_size = self._read_mtu(client)
            LOGGER.info("MTU = %s bytes", self.mtu_size)
            if self.writer_characteristic is None:
                LOGGER.warning("写特征 0xFFE9 未找到，寄存器写入不可用 / write characteristic missing")

            # 使用通知接收数据，比轮询读特征值稳定 use notifications, not polling
            await client.start_notify(self.notify_characteristic, self.onDataReceived)
            LOGGER.info("已订阅通知 / subscribed to %s", NOTIFY_UUID)

            await self._serve_until_link_lost(client)
        finally:
            # 先取消本会话的后台任务 cancel this session's background tasks
            self._cancel_background_tasks()
            try:
                await self._safe_disconnect(client)
            finally:
                self.client = None
                self.writer_characteristic = None
                self.notify_characteristic = None
                # 重连后必须重新对齐帧边界 resync frames on reconnect
                self.TempBytes.clear()

    async def _safe_disconnect(self, client):
        """Best-effort disconnect that never hides a cancellation.

        Args:
            client: The client of the current session.

        Returns:
            None
        """
        try:
            if client.is_connected:
                await asyncio.wait_for(client.disconnect(), timeout=5)
        except asyncio.CancelledError:
            raise
        except Exception as ex:
            LOGGER.debug("断开连接时出现异常 / disconnect error: %r", ex)

    async def _serve_until_link_lost(self, client):
        """Block until the link drops or ``closeDevice()`` is called.

        Starts the register polling loop and the silent-link watchdog for the
        current session, then waits for whichever of "stop" / "disconnected"
        happens first.

        Args:
            client: The connected client of the current session.

        Returns:
            None
        """
        if self.config.register_polling and self.writer_characteristic is not None:
            self._poll_task = asyncio.create_task(self._register_poll_loop(client))
        self._watchdog_task = asyncio.create_task(self._data_watchdog(client))

        done = set()
        stop_waiter = asyncio.create_task(self._stop_event.wait())
        drop_waiter = asyncio.create_task(self._disconnected_event.wait())
        try:
            done, _ = await asyncio.wait(
                {stop_waiter, drop_waiter}, return_when=asyncio.FIRST_COMPLETED
            )
        finally:
            stop_waiter.cancel()
            drop_waiter.cancel()

        if drop_waiter in done:
            LOGGER.warning("链路已断开 / link lost, will reconnect")
        else:
            LOGGER.info("收到关闭请求 / stop requested")

    def _cancel_background_tasks(self):
        """Cancel the polling and watchdog tasks of the current session.

        Returns:
            None
        """
        for attr in ("_poll_task", "_watchdog_task"):
            task = getattr(self, attr)
            if task is not None and not task.done():
                task.cancel()
            setattr(self, attr, None)

    async def _register_poll_loop(self, client):
        """Read magnetic, quaternion and battery registers periodically.

        The 0x55 0x61 stream arrives by notification, but magnetic field,
        quaternion and battery (0x64) values must be requested explicitly.
        Battery changes slowly, so it is only read once at start and then every
        10 seconds to keep the link traffic low.

        Args:
            client: Client of the current session; the loop exits when it drops.

        Returns:
            None
        """
        cfg = self.config
        try:
            await asyncio.sleep(cfg.register_poll_start_delay)
            next_battery = 0.0
            while self.isOpen and client.is_connected:
                now = time.monotonic()
                if now >= next_battery:
                    await self.readReg(0x64)
                    next_battery = now + 10.0
                await self.readReg(0x3A)
                await asyncio.sleep(cfg.register_poll_interval)
                await self.readReg(0x51)
                await asyncio.sleep(cfg.register_poll_interval)
        except asyncio.CancelledError:
            raise
        except Exception as ex:
            LOGGER.warning("寄存器轮询异常 / register polling stopped: %r", ex)

    async def _data_watchdog(self, client):
        """Force a reconnect when the link stays up but no data arrives.

        A BLE connection can report ``is_connected`` while the sensor stopped
        pushing notifications; closing such a link lets the supervisor rebuild
        it instead of waiting forever.

        Args:
            client: Client of the current session.

        Returns:
            None
        """
        timeout = self.config.data_watchdog_timeout
        if timeout <= 0:
            return
        interval = max(0.2, min(self.config.watchdog_poll_interval, timeout / 2.0))
        while self.isOpen and client.is_connected:
            await asyncio.sleep(interval)
            if not client.is_connected:
                return
            silence = time.monotonic() - (self._last_data_time or time.monotonic())
            if silence >= timeout:
                self.stats["forced_reconnects"] += 1
                LOGGER.warning("%.1fs 未收到数据，判定链路假死，主动重连 / no data for %.1fs",
                               silence, silence)
                try:
                    await client.disconnect()
                except asyncio.CancelledError:
                    raise
                except Exception as ex:
                    LOGGER.debug("watchdog disconnect error: %r", ex)
                return

    def _on_disconnected(self, client):
        """bleak ``disconnected_callback``: wake the supervisor on any drop.

        Args:
            client: The client that lost its link (unused).

        Returns:
            None
        """
        if not self.isOpen:
            LOGGER.debug("会话关闭引起的断开，不计入异常断线 / intentional disconnect")
            return
        self.stats["disconnects"] += 1
        LOGGER.warning("断线回调触发 / disconnected_callback fired")
        if self._loop is not None and self._disconnected_event is not None:
            try:
                self._loop.call_soon_threadsafe(self._disconnected_event.set)
            except RuntimeError:
                LOGGER.debug("事件循环已关闭，忽略断线事件 / loop already closed")

    def _resolve_characteristics(self, client):
        """Locate the FFE4 (notify) and FFE9 (write) characteristics.

        The official service UUID is tried first; as a fallback all services
        are searched, because some firmware revisions renumber the service.

        Args:
            client: Connected client whose services are resolved.

        Returns:
            None; fills ``notify_characteristic`` / ``writer_characteristic``.
        """
        self.notify_characteristic = None
        self.writer_characteristic = None

        services = list(client.services)
        for service in services:
            if str(service.uuid).lower() == SERVICE_UUID:
                self._scan_characteristics(service)
        if self.notify_characteristic is not None:
            return
        # 兜底：在所有服务中查找 fallback across all services
        for service in services:
            if str(service.uuid).lower() == SERVICE_UUID:
                continue
            self._scan_characteristics(service)

    def _scan_characteristics(self, service):
        """Pick the notify/write characteristics out of one service.

        Args:
            service: A ``BleakGATTService`` instance.

        Returns:
            None
        """
        for characteristic in service.characteristics:
            uuid = str(characteristic.uuid).lower()
            if uuid == NOTIFY_UUID and self.notify_characteristic is None:
                self.notify_characteristic = characteristic
            elif uuid == WRITE_UUID and self.writer_characteristic is None:
                self.writer_characteristic = characteristic

    @staticmethod
    def _read_mtu(client):
        """Return the negotiated MTU, or None if the backend cannot report it.

        Args:
            client: Connected client.

        Returns:
            int | None: MTU in bytes (BlueZ always reports 23).
        """
        try:
            return client.mtu_size
        except Exception as ex:
            LOGGER.debug("MTU 不可用 / MTU not available: %r", ex)
            return None

    async def _sleep_or_stop(self, delay):
        """Sleep before the next attempt, returning early on close request.

        Args:
            delay: Seconds to wait.

        Returns:
            bool: True when ``closeDevice()`` interrupted the wait.
        """
        try:
            await asyncio.wait_for(self._stop_event.wait(), timeout=delay)
            return True
        except asyncio.TimeoutError:
            return False

    # 关闭设备  close Device
    def closeDevice(self):
        """Stop the session; safe to call from another thread (e.g. a GUI).

        Sets the stop flag, wakes the supervisor and lets ``openDevice()``
        disconnect and return. Calling it when nothing runs is a no-op.

        Args:
            None

        Returns:
            None
        """
        self.isOpen = False
        if self._stop_event is not None and self._loop is not None:
            try:
                self._loop.call_soon_threadsafe(self._stop_event.set)
            except RuntimeError:
                LOGGER.debug("事件循环已关闭，忽略关闭请求 / loop already closed")
        LOGGER.info("关闭请求已提交 / close requested")

    def getStats(self):
        """Return a snapshot of the link statistics collected so far.

        Returns:
            dict: counters plus live link state (``connected``, ``mtu_size``,
            ``silence_s``). The caller may mutate the returned copy.

        Example:
            >>> print(device.getStats()["frames"])
        """
        stats = dict(self.stats)
        stats["connected"] = self.is_connected
        stats["mtu_size"] = self.mtu_size
        stats["rate_code"] = self.deviceData.get("RateCode")
        stats["silence_s"] = (None if self._last_data_time is None
                              else round(time.monotonic() - self._last_data_time, 3))
        return stats

    @property
    def is_connected(self):
        """bool: True while the underlying bleak client is connected."""
        return self.client is not None and self.client.is_connected

    # region 数据解析 data analysis
    # 串口数据处理  Serial port data processing
    def onDataReceived(self, sender, data):
        """Handle one BLE notification and update link statistics.

        Args:
            sender: Characteristic that fired the notification (unused).
            data: Notification payload; may be a fragment of a 20-byte frame.

        Returns:
            None
        """
        now = time.monotonic()
        if self._last_data_time is not None:
            silence = now - self._last_data_time
            if silence > self.stats["longest_silence_s"]:
                self.stats["longest_silence_s"] = round(silence, 3)
        self._last_data_time = now
        self.stats["bytes"] += len(data)
        self.stats["last_frame_wall_time"] = time.time()

        self.TempBytes.extend(bytes(data))
        self._drain_frames()

    def _drain_frames(self):
        """Extract every complete 20-byte frame currently in the buffer.

        Bytes are dropped until a ``0x55 0x61`` / ``0x55 0x71`` header is
        found, so a truncated or garbled notification cannot shift the frame
        boundary permanently.

        Returns:
            None
        """
        buffer = self.TempBytes
        while True:
            while buffer and buffer[0] != 0x55:
                del buffer[0]
            if len(buffer) < 2:
                return
            if buffer[1] not in (0x61, 0x71):
                del buffer[0]
                continue
            if len(buffer) < FRAME_LEN:
                return
            frame = buffer[:FRAME_LEN]
            del buffer[:FRAME_LEN]
            self.stats["frames"] += 1
            self.processData(frame)

    def _emit_frame(self, frame_type, values):
        """Forward one parsed frame to ``frame_callback`` when configured.

        Args:
            frame_type: ``"acc_gyro_angle"``, ``"magnetic"`` or ``"quaternion"``.
            values: Dict of the keys that were just written to ``deviceData``.

        Returns:
            None
        """
        if self.frame_callback is None:
            return
        try:
            self.frame_callback(self, frame_type, values)
        except Exception:
            LOGGER.exception("frame_callback 异常 / frame_callback failed")

    # 数据解析 data analysis
    def processData(self, Bytes):
        if Bytes[1] == 0x61:
            Ax = self.getSignInt16(Bytes[3] << 8 | Bytes[2]) / 32768 * 16
            Ay = self.getSignInt16(Bytes[5] << 8 | Bytes[4]) / 32768 * 16
            Az = self.getSignInt16(Bytes[7] << 8 | Bytes[6]) / 32768 * 16
            Gx = self.getSignInt16(Bytes[9] << 8 | Bytes[8]) / 32768 * 2000
            Gy = self.getSignInt16(Bytes[11] << 8 | Bytes[10]) / 32768 * 2000
            Gz = self.getSignInt16(Bytes[13] << 8 | Bytes[12]) / 32768 * 2000
            AngX = self.getSignInt16(Bytes[15] << 8 | Bytes[14]) / 32768 * 180
            AngY = self.getSignInt16(Bytes[17] << 8 | Bytes[16]) / 32768 * 180
            AngZ = self.getSignInt16(Bytes[19] << 8 | Bytes[18]) / 32768 * 180
            values = {
                "AccX": round(Ax, 3), "AccY": round(Ay, 3), "AccZ": round(Az, 3),
                "AsX": round(Gx, 3), "AsY": round(Gy, 3), "AsZ": round(Gz, 3),
                "AngX": round(AngX, 3), "AngY": round(AngY, 3), "AngZ": round(AngZ, 3),
            }
            self.deviceData.update(values)
            self._emit_frame("acc_gyro_angle", values)
            self.callback_method(self)
        else:
            # 磁场 magnetic field
            if Bytes[2] == 0x3A:
                Hx = self.getSignInt16(Bytes[5] << 8 | Bytes[4]) / 120
                Hy = self.getSignInt16(Bytes[7] << 8 | Bytes[6]) / 120
                Hz = self.getSignInt16(Bytes[9] << 8 | Bytes[8]) / 120
                values = {"HX": round(Hx, 3), "HY": round(Hy, 3), "HZ": round(Hz, 3)}
                self.deviceData.update(values)
                self._emit_frame("magnetic", values)
            # 四元数 Quaternion
            elif Bytes[2] == 0x51:
                Q0 = self.getSignInt16(Bytes[5] << 8 | Bytes[4]) / 32768
                Q1 = self.getSignInt16(Bytes[7] << 8 | Bytes[6]) / 32768
                Q2 = self.getSignInt16(Bytes[9] << 8 | Bytes[8]) / 32768
                Q3 = self.getSignInt16(Bytes[11] << 8 | Bytes[10]) / 32768
                values = {
                    "Q0": round(Q0, 5), "Q1": round(Q1, 5),
                    "Q2": round(Q2, 5), "Q3": round(Q3, 5),
                }
                self.deviceData.update(values)
                self._emit_frame("quaternion", values)
            # 电量 Battery (register 0x64, unit 0.01 V)
            elif Bytes[2] == 0x64:
                raw = Bytes[4] | (Bytes[5] << 8)
                values = {
                    "Voltage": round(raw / 100.0, 2),
                    "BatteryPercent": self.voltage_to_percent(raw),
                }
                self.deviceData.update(values)
                self._emit_frame("battery", values)
            # 输出速率 RRATE（读回校验用）Output rate read-back
            elif Bytes[2] == 0x03:
                raw = Bytes[4] | (Bytes[5] << 8)
                values = {"RateCode": raw}
                self.deviceData.update(values)
                self._emit_frame("rate", values)
            else:
                pass

    # 获得int16有符号数 Obtain int16 signed number
    @staticmethod
    def getSignInt16(num):
        if num >= pow(2, 15):
            num -= pow(2, 16)
        return num

    @staticmethod
    def voltage_to_percent(raw_mv):
        """Convert the raw register-0x64 voltage to the official percentage.

        Args:
            raw_mv: Raw value in 0.01 V units (e.g. 390 -> 3.90 V).

        Returns:
            int: 0-100 battery percentage.

        Example:
            >>> DeviceModel.voltage_to_percent(390)
            75
        """
        if raw_mv > 396:
            return 100
        if raw_mv >= 393:
            return 90
        if raw_mv >= 387:
            return 75
        if raw_mv >= 382:
            return 60
        if raw_mv >= 379:
            return 50
        if raw_mv >= 377:
            return 40
        if raw_mv >= 373:
            return 30
        if raw_mv >= 370:
            return 20
        if raw_mv >= 368:
            return 15
        if raw_mv >= 350:
            return 10
        if raw_mv >= 340:
            return 5
        return 0

    # endregion

    # 发送串口数据 Sending serial port data
    async def sendData(self, data):
        """Write one command frame to the FFE9 characteristic.

        Writes are serialized with an ``asyncio.Lock`` (BlueZ raises
        "Operation already in progress" when two GATT writes overlap), retried
        ``config.write_retries`` times and use the configured response mode.

        Args:
            data: Iterable of bytes, usually ``get_readBytes``/``get_writeBytes``.

        Returns:
            bool: True when the frame was written, False when the link is not
            ready or every attempt failed.
        """
        if self.writer_characteristic is None:
            LOGGER.debug("写特征值未就绪，丢弃指令 / write characteristic not ready")
            return False
        if self.client is None or not self.client.is_connected:
            LOGGER.debug("链路未连接，丢弃指令 / link down, frame dropped")
            return False
        if self._write_lock is None:
            self._write_lock = asyncio.Lock()

        payload = bytes(data)
        attempts = 1 + max(0, self.config.write_retries)
        async with self._write_lock:
            for attempt in range(1, attempts + 1):
                try:
                    await self.client.write_gatt_char(
                        self.writer_characteristic,
                        payload,
                        response=self.config.write_with_response,
                    )
                    return True
                except asyncio.CancelledError:
                    raise
                except Exception as ex:
                    LOGGER.warning("写入失败 (%d/%d) / write failed: %r",
                                   attempt, attempts, ex)
                    if attempt < attempts:
                        await asyncio.sleep(0.05 * attempt)
        return False

    # 读取寄存器 read register
    async def readReg(self, regAddr):
        """Request one register: ``FF AA 27 <addr> 00``.

        Args:
            regAddr: Register address, e.g. ``0x3A`` (magnetic) or ``0x51``.

        Returns:
            bool: True when the request frame was written.

        Example:
            >>> await device.readReg(0x3A)
        """
        return await self.sendData(self.get_readBytes(regAddr))

    # 写入寄存器 Write Register
    async def writeReg(self, regAddr, sValue):
        """Unlock, write one register and save it to flash.

        Args:
            regAddr: Register address.
            sValue: 16-bit unsigned value.

        Returns:
            bool: True when the value frame was written.
        """
        # 解锁 unlock
        await self.unlock()
        # 延迟100ms Delay 100ms
        await asyncio.sleep(0.1)
        # 封装写入指令并向串口发送数据
        ok = await self.sendData(self.get_writeBytes(regAddr, sValue))
        # 延迟100ms Delay 100ms
        await asyncio.sleep(0.1)
        # 保存 save
        await self.save()
        return ok

    # 读取指令封装 Read instruction encapsulation
    @staticmethod
    def get_readBytes(regAddr):
        # 初始化
        tempBytes = [None] * 5
        tempBytes[0] = 0xff
        tempBytes[1] = 0xaa
        tempBytes[2] = 0x27
        tempBytes[3] = regAddr
        tempBytes[4] = 0
        return tempBytes

    # 写入指令封装 Write instruction encapsulation
    @staticmethod
    def get_writeBytes(regAddr, rValue):
        # 初始化
        tempBytes = [None] * 5
        tempBytes[0] = 0xff
        tempBytes[1] = 0xaa
        tempBytes[2] = regAddr
        tempBytes[3] = rValue & 0xff
        tempBytes[4] = rValue >> 8
        return tempBytes

    # 解锁 unlock
    async def unlock(self):
        """Send the unlock sequence required before writing registers.

        Returns:
            bool: True when the unlock frame was written.
        """
        return await self.sendData(self.get_writeBytes(0x69, 0xB588))

    # 保存 save
    async def save(self):
        """Ask the sensor to store the current register values to flash.

        Returns:
            bool: True when the save frame was written.
        """
        return await self.sendData(self.get_writeBytes(0x00, 0x0000))
