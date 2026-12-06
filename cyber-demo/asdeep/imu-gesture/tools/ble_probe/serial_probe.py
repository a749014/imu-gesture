"""用 Windows 串口 API（ctypes）探测蓝牙 SPP 口：打开 COM 口读原始字节并打印十六进制。

用法：
    python tools\\serial_probe.py                 # 依次试 COM5/COM6，各 115200 与 9600
    python tools\\serial_probe.py COM5 115200 3  # 指定端口/波特率/秒数
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import sys
import time

kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

GENERIC_READ = 0x80000000
GENERIC_WRITE = 0x40000000
OPEN_EXISTING = 3
INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value
PURGE_RXCLEAR = 0x0008


class DCB(ctypes.Structure):
    _fields_ = [
        ("DCBlength", wt.DWORD),
        ("BaudRate", wt.DWORD),
        ("fBinary", wt.DWORD, 1),
        ("fParity", wt.DWORD, 1),
        ("fOutxCtsFlow", wt.DWORD, 1),
        ("fOutxDsrFlow", wt.DWORD, 1),
        ("fDtrControl", wt.DWORD, 2),
        ("fDsrSensitivity", wt.DWORD, 1),
        ("fTXContinueOnXoff", wt.DWORD, 1),
        ("fOutX", wt.DWORD, 1),
        ("fInX", wt.DWORD, 1),
        ("fErrorChar", wt.DWORD, 1),
        ("fNull", wt.DWORD, 1),
        ("fRtsControl", wt.DWORD, 2),
        ("fAbortOnError", wt.DWORD, 1),
        ("fDummy2", wt.DWORD, 17),
        ("wReserved", wt.WORD),
        ("XonLim", wt.WORD),
        ("XoffLim", wt.WORD),
        ("ByteSize", wt.BYTE),
        ("Parity", wt.BYTE),
        ("StopBits", wt.BYTE),
        ("XonChar", ctypes.c_char),
        ("XoffChar", ctypes.c_char),
        ("ErrorChar", ctypes.c_char),
        ("EofChar", ctypes.c_char),
        ("EvtChar", ctypes.c_char),
        ("wReserved1", wt.WORD),
    ]


class COMMTIMEOUTS(ctypes.Structure):
    _fields_ = [
        ("ReadIntervalTimeout", wt.DWORD),
        ("ReadTotalTimeoutMultiplier", wt.DWORD),
        ("ReadTotalTimeoutConstant", wt.DWORD),
        ("WriteTotalTimeoutMultiplier", wt.DWORD),
        ("WriteTotalTimeoutConstant", wt.DWORD),
    ]


def open_port(name: str, baud: int):
    path = f"\\\\.\\{name}"
    h = kernel32.CreateFileW(
        path, GENERIC_READ | GENERIC_WRITE, 0, None, OPEN_EXISTING, 0, None
    )
    if h == INVALID_HANDLE_VALUE or h is None:
        return None, f"打开失败 err={ctypes.get_last_error()}"

    dcb = DCB()
    dcb.DCBlength = ctypes.sizeof(DCB)
    if not kernel32.BuildCommDCBW(f"baud={baud} parity=N data=8 stop=1", ctypes.byref(dcb)):
        kernel32.CloseHandle(h)
        return None, "BuildCommDCB 失败"
    if not kernel32.SetCommState(h, ctypes.byref(dcb)):
        err = ctypes.get_last_error()
        kernel32.CloseHandle(h)
        return None, f"SetCommState 失败 err={err}"

    to = COMMTIMEOUTS(50, 0, 200, 0, 200)
    kernel32.SetCommTimeouts(h, ctypes.byref(to))
    kernel32.PurgeComm(h, PURGE_RXCLEAR)
    return h, "ok"


def read_bytes(h, seconds: float) -> bytearray:
    buf = ctypes.create_string_buffer(512)
    got = wt.DWORD(0)
    data = bytearray()
    t0 = time.time()
    while time.time() - t0 < seconds:
        if kernel32.ReadFile(h, buf, 512, ctypes.byref(got), None):
            data.extend(buf.raw[: got.value])
        else:
            time.sleep(0.02)
    return data


def probe(name: str, baud: int, seconds: float) -> None:
    h, msg = open_port(name, baud)
    if h is None:
        print(f"[{name} @ {baud}] {msg}")
        return
    try:
        data = read_bytes(h, seconds)
    finally:
        kernel32.CloseHandle(h)
    frames = data.count(0x55)
    head = " ".join(f"{b:02x}" for b in data[:64]) or "(无数据)"
    print(f"[{name} @ {baud}] {len(data)} 字节, 0x55 次数={frames}\n  首 64 字节: {head}")


def main() -> None:
    args = sys.argv[1:]
    if args:
        name = args[0]
        baud = int(args[1]) if len(args) > 1 else 115200
        seconds = float(args[2]) if len(args) > 2 else 3.0
        probe(name, baud, seconds)
        return
    for name in ("COM5", "COM6"):
        for baud in (115200, 9600):
            probe(name, baud, 2.0)


if __name__ == "__main__":
    main()
