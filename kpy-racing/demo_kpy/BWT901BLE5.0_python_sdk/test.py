# coding:UTF-8
"""Entry point: scan for a WT sensor and keep a reliable BLE session open.

Usage (conda environment that has bleak installed)::

    conda activate guanganzhiyi
    python test.py

Set ``TARGET_MAC`` to skip the interactive scan. Every reliability knob is in
``CONFIG``; ``ble_config.BleReliabilityConfig`` documents meaning and ranges.
"""

import asyncio
import logging

import bleak

import device_model
from ble_config import BleReliabilityConfig

LOGGER = logging.getLogger("wt901")

# ---------------------------------------------------------------------------
# 可调参数 Tunables
# 每个字段都会传给 bleak 或用于链路监督，含义/范围见 ble_config.py
# ---------------------------------------------------------------------------
CONFIG = BleReliabilityConfig(
    scan_timeout=20.0,          # BleakScanner 扫描超时（弱信号可加大到 30-60s）
    scan_retries=3,             # 按地址扫描的重试次数
    connect_timeout=15.0,       # BleakClient(timeout=...)（弱信号可加大）
    auto_reconnect=True,        # disconnected_callback + 自动重连
    reconnect_delay_initial=1.0,
    reconnect_delay_max=30.0,
    max_reconnect_attempts=0,   # 0 = 无限重连
    data_watchdog_timeout=5.0,  # 0 = 关闭"假死"看门狗
    write_with_response=None,   # None=按特征属性自动, True=有应答写入
    write_retries=2,
    register_polling=True,
    register_poll_interval=0.2,
)

# 目标 MAC；None 表示扫描后手动输入 Target MAC, None = scan then ask
TARGET_MAC = None

# 扫描时匹配的设备名关键字 Name keyword used while scanning
NAME_KEYWORD = "WT"

# 统计打印间隔（秒），0 表示不打印 Stats print interval, 0 disables
STATS_INTERVAL = 10.0


# 扫描蓝牙设备并过滤名称
# Scan Bluetooth devices and filter names
async def scan(timeout=None, keyword=NAME_KEYWORD):
    """Scan advertisements and let the user pick one device by MAC.

    Args:
        timeout: Scan duration in seconds; defaults to ``CONFIG.scan_timeout``.
        keyword: Only devices whose name contains this string are listed.

    Returns:
        bleak.backends.device.BLEDevice | None: the chosen device, or None.
    """
    timeout = CONFIG.scan_timeout if timeout is None else timeout
    print("Searching for Bluetooth devices......")
    try:
        devices = await bleak.BleakScanner.discover(timeout=timeout)
    except Exception as ex:
        LOGGER.error("Bluetooth search failed to start: %r", ex)
        return None

    print("Search ended")
    found = []
    for device in devices:
        if device.name is not None and keyword.lower() in device.name.lower():
            found.append(device)
            print(f"  {device.address}  {device.name}")

    if not found:
        print("No devices found in this search!")
        return None

    mac = await asyncio.to_thread(
        input, "Please enter the Mac address you want to connect to (e.g. DF:E9:1F:2C:BD:59)："
    )
    mac = mac.strip().upper()
    for device in devices:
        if device.address.upper() == mac:
            return device
    LOGGER.error("MAC %s not found in the last scan", mac)
    return None


# 指定MAC地址搜索并连接设备
# Specify MAC address to search and connect devices
async def scanByMac(device_mac, timeout=None, retries=None):
    """Find one device by address, retrying and falling back to a broadcast scan.

    ``find_device_by_address`` is faster and more robust than a full discovery
    because it stops as soon as the address shows up. If it still fails, a
    normal discovery is used as a fallback.

    Args:
        device_mac: Address string, e.g. ``"C6:46:21:41:0B:BD"``
            (on macOS this is the CoreBluetooth UUID).
        timeout: Per-attempt scan timeout in seconds.
        retries: Number of attempts before giving up.

    Returns:
        bleak.backends.device.BLEDevice | None
    """
    timeout = CONFIG.scan_timeout if timeout is None else timeout
    retries = CONFIG.scan_retries if retries is None else retries
    target = device_mac.strip().upper()

    for attempt in range(1, retries + 1):
        print(f"Searching for {target} ({attempt}/{retries})......")
        try:
            device = await bleak.BleakScanner.find_device_by_address(target, timeout=timeout)
        except Exception as ex:
            LOGGER.warning("address scan failed: %r", ex)
            device = None
        if device is not None:
            return device

        # 兜底：全量广播扫描后按地址匹配 fallback to a broadcast scan
        try:
            devices = await bleak.BleakScanner.discover(timeout=timeout)
        except Exception as ex:
            LOGGER.warning("broadcast scan failed: %r", ex)
            continue
        for device in devices:
            if device.address.upper() == target:
                return device

        LOGGER.warning("未找到 %s / not found in attempt %d", target, attempt)

    LOGGER.error("按地址扫描失败 / device %s not found after %d attempts", target, retries)
    return None


# 数据更新时会调用此方法 This method will be called when data is updated
def updateData(DeviceModel):
    """Print the latest device data (called for every parsed 0x61 frame).

    Args:
        DeviceModel: The ``DeviceModel`` whose ``deviceData`` was updated.

    Returns:
        None

    Example:
        >>> print(DeviceModel.get("AccX"))
    """
    # 直接打印出设备数据字典 Directly print out the device data dictionary
    print(DeviceModel.deviceData)


async def printStatsPeriodically(device, interval=STATS_INTERVAL):
    """Log ``device.getStats()`` every ``interval`` seconds.

    Args:
        device: The ``DeviceModel`` to report on.
        interval: Seconds between two reports; ``0`` disables reporting.

    Returns:
        None
    """
    if interval <= 0:
        return
    while True:
        await asyncio.sleep(interval)
        stats = device.getStats()
        LOGGER.info(
            "stats: connected=%s frames=%d reconnects=%d disconnects=%d "
            "longest_silence=%.2fs silence=%ss mtu=%s",
            stats["connected"], stats["frames"], stats["forced_reconnects"],
            stats["disconnects"], stats["longest_silence_s"],
            stats["silence_s"], stats["mtu_size"],
        )


async def main():
    """Scan, connect and supervise the sensor until Ctrl+C is pressed.

    Returns:
        None
    """
    ble_device = await (scanByMac(TARGET_MAC) if TARGET_MAC else scan())
    if ble_device is None:
        print("This BLEDevice was not found!!")
        return

    # 创建设备 Create device
    device = device_model.DeviceModel("MyBle5.0", ble_device, updateData, config=CONFIG)
    stats_task = asyncio.create_task(printStatsPeriodically(device))
    try:
        # 开始连接设备（内部自动重连）Start connecting (auto-reconnects)
        await device.openDevice()
    finally:
        stats_task.cancel()
        await asyncio.gather(stats_task, return_exceptions=True)
        device.closeDevice()


if __name__ == '__main__':
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("已手动停止 / stopped by user")
