"""Window metadata and coordinate transforms; no game memory or input access."""

import ctypes
import math
import os
from ctypes import wintypes
from dataclasses import dataclass

import psutil
import pywintypes
import win32con
import win32gui
import win32process

from .capture import monitor_for_window, native_monitors
from .core import GAME_PROCESSES, Region
from .windows import physical_coordinates

GAME_PROCESS = GAME_PROCESSES[0]


def contains(outer, inner):
    return (
        outer[0] <= inner[0] < inner[2] <= outer[2]
        and outer[1] <= inner[1] < inner[3] <= outer[3]
    )


def absolute_region(region):
    x, y = region.monitor[:2]
    a, b, c, d = region.crop
    return (x + a, y + b, x + c, y + d)


def validate_relative(values):
    if (
        not isinstance(values, (tuple, list))
        or len(values) != 4
        or any(
            isinstance(v, bool)
            or not isinstance(v, (int, float))
            or not math.isfinite(v)
            for v in values
        )
    ):
        raise ValueError("窗口相对区域须为四个有限数值")
    x1, y1, x2, y2 = values
    if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
        raise ValueError("窗口相对区域超出客户区")
    return tuple(float(v) for v in values)


def relative_region(region, client):
    box = absolute_region(region)
    if not contains(client, box):
        raise ValueError("原识别区域不完全位于游戏客户区，请重新框选")
    x, y, right, bottom = client
    return validate_relative(
        (
            (box[0] - x) / (right - x),
            (box[1] - y) / (bottom - y),
            (box[2] - x) / (right - x),
            (box[3] - y) / (bottom - y),
        )
    )


def resolve_region(relative, client, monitors):
    relative = validate_relative(relative)
    left, top, right, bottom = client
    box = (
        left + round(relative[0] * (right - left)),
        top + round(relative[1] * (bottom - top)),
        left + round(relative[2] * (right - left)),
        top + round(relative[3] * (bottom - top)),
    )
    for screen, monitor in monitors.items():
        if contains(monitor, box):
            region = Region(
                screen,
                tuple(monitor),
                (
                    box[0] - monitor[0],
                    box[1] - monitor[1],
                    box[2] - monitor[0],
                    box[3] - monitor[1],
                ),
            )
            region.validate()
            return region
    raise ValueError("识别区域跨越显示器或移出屏幕，已暂挂，移回单个显示器后恢复")


def logical_rect(box, monitor, logical):
    """Map physical GLOBAL bounds onto a Qt screen, including negative origins."""
    sx = logical[2] / (monitor[2] - monitor[0])
    sy = logical[3] / (monitor[3] - monitor[1])
    x1 = logical[0] + round((box[0] - monitor[0]) * sx)
    y1 = logical[1] + round((box[1] - monitor[1]) * sy)
    x2 = logical[0] + round((box[2] - monitor[0]) * sx)
    y2 = logical[1] + round((box[3] - monitor[1]) * sy)
    return (x1, y1, x2 - x1, y2 - y1)


@dataclass(frozen=True)
class WindowSnapshot:
    hwnd: int
    pid: int
    title: str
    client: tuple[int, int, int, int]
    screen: str
    monitor: tuple[int, int, int, int]
    dpi: int
    foreground: bool
    visible: bool = True
    minimized: bool = False

    @property
    def identity(self):
        return (self.pid, self.hwnd)

    @property
    def layout(self):
        return (
            self.identity,
            self.client[2] - self.client[0],
            self.client[3] - self.client[1],
            self.dpi,
            self.screen,
            self.monitor,
        )


class WindowsProvider:
    def __init__(self):
        self.companion_windows = frozenset()
        self.companion_pid = None
        self.api = ctypes.WinDLL("user32", use_last_error=True)
        self.gui, self.process = win32gui, win32process
        # pywin32 312 does not expose these modern APIs. Keep the native handle
        # signatures also used by controlled-window diagnostic scripts.
        self.api.GetDpiForWindow.argtypes = [wintypes.HWND]
        self.api.GetDpiForWindow.restype = wintypes.UINT
        self.api.GetForegroundWindow.argtypes = []
        self.api.GetForegroundWindow.restype = wintypes.HWND
        self.dwm = ctypes.WinDLL("dwmapi")
        self.dwm.DwmGetWindowAttribute.argtypes = [
            wintypes.HWND,
            wintypes.DWORD,
            ctypes.c_void_p,
            wintypes.DWORD,
        ]
        self.dwm.DwmGetWindowAttribute.restype = ctypes.c_long

    def set_companion_windows(self, handles, game_pid):
        """Only explicitly registered visible app HWNDs retain game active state."""
        allowed = set()
        for hwnd in handles:
            try:
                _, owner = self.process.GetWindowThreadProcessId(hwnd)
                if owner == os.getpid() and self.gui.IsWindowVisible(hwnd):
                    allowed.add(int(hwnd))
            except pywintypes.error:
                continue  # The registered companion may already have closed.
        self.companion_pid = game_pid
        self.companion_windows = frozenset(allowed)

    def is_foreground(self, game_pid):
        try:
            hwnd = int(self.gui.GetForegroundWindow() or 0)
            if not hwnd:
                return False
            _, owner = self.process.GetWindowThreadProcessId(hwnd)
            return owner == game_pid or (
                game_pid == self.companion_pid
                and hwnd in self.companion_windows
                and owner == os.getpid()
                and bool(self.gui.IsWindowVisible(hwnd))
            )
        except pywintypes.error:
            return False

    @physical_coordinates
    def snapshot(self, hwnd, pid=None):
        try:
            if not self.gui.IsWindow(hwnd):
                return None
            _, actual = self.process.GetWindowThreadProcessId(hwnd)
            if pid is not None and actual != pid:
                return None
            _, _, right, bottom = self.gui.GetClientRect(hwnd)
            x, y = self.gui.ClientToScreen(hwnd, (0, 0))
            if right <= 0 or bottom <= 0:
                return None
            cloaked = wintypes.DWORD()
            self.dwm.DwmGetWindowAttribute(
                hwnd, 14, ctypes.byref(cloaked), ctypes.sizeof(cloaked)
            )
            screen, monitor = monitor_for_window(hwnd)
            return WindowSnapshot(
                int(hwnd), actual, self.gui.GetWindowText(hwnd),
                (x, y, x + right, y + bottom), screen, monitor,
                int(self.api.GetDpiForWindow(hwnd) or 96),
                self.is_foreground(actual),
                bool(self.gui.IsWindowVisible(hwnd)) and not cloaked.value,
                bool(self.gui.IsIconic(hwnd)),
            )
        except pywintypes.error:
            # Native BOOL calls previously returned failure for a destroyed HWND.
            return None

    @physical_coordinates
    def discover(self, process_name=GAME_PROCESS):
        # Both Steam executable names belong to the supported game family.
        # Expand old single-name settings as well, so existing users need no reset.
        names = {name.casefold() for name in GAME_PROCESSES}
        if process_name.casefold() not in names:
            names = {process_name.casefold()}  # Explicit diagnostic targets stay exact.
        pids = {
            p.pid
            for p in psutil.process_iter(["name"])
            if (p.info["name"] or "").casefold() in names
        }
        best = {}

        def callback(hwnd, data):
            try:
                _, pid = self.process.GetWindowThreadProcessId(hwnd)
                if pid not in pids or self.gui.GetWindow(hwnd, win32con.GW_OWNER):
                    return True
                value = self.snapshot(hwnd, pid)
                if value and value.visible:
                    area = (value.client[2] - value.client[0]) * (
                        value.client[3] - value.client[1]
                    )
                    old = best.get(pid)
                    if old is None or area > (old.client[2] - old.client[0]) * (
                        old.client[3] - old.client[1]
                    ):
                        best[pid] = value
            except (OSError, pywintypes.error):
                pass
            return True

        try:
            self.gui.EnumWindows(callback, None)
        except pywintypes.error as error:
            raise OSError(0, error.strerror, None, error.winerror) from None
        return sorted(best.values(), key=lambda item: item.pid)

    def monitors(self):
        return native_monitors()
