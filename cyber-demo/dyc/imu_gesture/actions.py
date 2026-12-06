"""把识别出的手势映射成 Windows 电脑指令。

只用 ctypes 调 user32，无需额外依赖；dry_run 模式下只返回描述、不真正执行。
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
import webbrowser

KEYEVENTF_EXTENDEDKEY = 0x0001
KEYEVENTF_KEYUP = 0x0002

VK: dict[str, int] = {
    "ctrl": 0x11, "control": 0x11, "alt": 0x12, "shift": 0x10, "win": 0x5B,
    "tab": 0x09, "enter": 0x0D, "return": 0x0D, "esc": 0x1B, "escape": 0x1B,
    "space": 0x20, "backspace": 0x08, "delete": 0x2E, "del": 0x2E,
    "pageup": 0x21, "page_up": 0x21, "pagedown": 0x22, "page_down": 0x22,
    "home": 0x24, "end": 0x23, "insert": 0x2D,
    "up": 0x26, "down": 0x28, "left": 0x25, "right": 0x27,
    "play_pause": 0xB3, "next_track": 0xB0, "prev_track": 0xB1,
    "volume_up": 0xAF, "volume_down": 0xAE, "mute": 0xAD,
    "browser_back": 0xA6, "browser_forward": 0xA7,
    "browser_refresh": 0xA8, "browser_home": 0xAC,
    "media_play_pause": 0xB3, "media_next": 0xB0, "media_prev": 0xB1,
    "f1": 0x70, "f2": 0x71, "f3": 0x72, "f4": 0x73, "f5": 0x74,
    "f6": 0x75, "f7": 0x76, "f8": 0x77, "f9": 0x78, "f10": 0x79,
    "f11": 0x7A, "f12": 0x7B,
}

_EXTENDED = {0xB0, 0xB1, 0xB3, 0xAD, 0xAE, 0xAF, 0xAC, 0xA6, 0xA7, 0xA8,
             0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28, 0x2D, 0x2E}


def _vk(key: str) -> int:
    k = key.strip().lower()
    if k in VK:
        return VK[k]
    if len(k) == 1 and k.isalpha():
        return ord(k.upper())
    if len(k) == 1 and k.isdigit():
        return ord(k)
    raise KeyError(f"未知按键: {key}")


def _key_event(vk: int, up: bool = False) -> None:
    flags = KEYEVENTF_EXTENDEDKEY if vk in _EXTENDED else 0
    if up:
        flags |= KEYEVENTF_KEYUP
    ctypes = __import__("ctypes")
    ctypes.windll.user32.keybd_event(vk, 0, flags, 0)


def press(key: str, times: int = 1) -> None:
    vk = _vk(key)
    for _ in range(times):
        _key_event(vk)
        _key_event(vk, up=True)
        time.sleep(0.02)


def hotkey(keys: list[str]) -> None:
    vks = [_vk(k) for k in keys]
    for vk in vks[:-1]:
        _key_event(vk)
        time.sleep(0.01)
    time.sleep(0.02)
    _key_event(vks[-1])
    _key_event(vks[-1], up=True)
    for vk in reversed(vks[:-1]):
        _key_event(vk, up=True)
        time.sleep(0.01)


def describe(spec: dict) -> str:
    kind = spec.get("type", "key")
    if kind == "key":
        return f"按键 {spec.get('key')}"
    if kind == "media":
        return f"媒体键 {spec.get('key')}"
    if kind == "hotkey":
        return "快捷键 " + "+".join(spec.get("keys", []))
    if kind == "url":
        return f"打开网址 {spec.get('target')}"
    if kind == "open":
        return f"启动程序 {spec.get('target')}"
    if kind == "cmd":
        return f"执行命令 {spec.get('target')}"
    return f"未知动作 {spec}"


def run_action(spec: dict, dry_run: bool = False) -> str:
    desc = describe(spec)
    if dry_run or sys.platform != "win32":
        return f"[dry-run] {desc}"

    kind = spec.get("type", "key")
    if kind == "key":
        press(spec["key"], int(spec.get("times", 1)))
    elif kind == "media":
        press(spec["key"])
    elif kind == "hotkey":
        hotkey(list(spec["keys"]))
    elif kind == "url":
        webbrowser.open(spec["target"])
    elif kind == "open":
        os.startfile(spec["target"])  # type: ignore[attr-defined]
    elif kind == "cmd":
        subprocess.Popen(spec["target"], shell=True)
    else:
        raise ValueError(desc)
    return desc
