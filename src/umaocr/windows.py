import ctypes
from ctypes import wintypes
from functools import wraps

import pywintypes
import win32con
import win32gui
from PySide6.QtCore import QAbstractNativeEventFilter


def physical_coordinates(function):
    """Keep Win32 metadata physical even in a non-Qt diagnostic process."""

    @wraps(function)
    def wrapped(*args, **kwargs):
        api = ctypes.WinDLL("user32", use_last_error=True)
        api.SetThreadDpiAwarenessContext.argtypes = [ctypes.c_void_p]
        api.SetThreadDpiAwarenessContext.restype = ctypes.c_void_p
        old = api.SetThreadDpiAwarenessContext(ctypes.c_void_p(-4))
        if not old:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            return function(*args, **kwargs)
        finally:
            if old:
                api.SetThreadDpiAwarenessContext(old)

    return wrapped


def exclude_capture(widget):
    api = ctypes.WinDLL("user32", use_last_error=True)
    api.SetWindowDisplayAffinity.argtypes = [wintypes.HWND, wintypes.DWORD]
    api.SetWindowDisplayAffinity.restype = wintypes.BOOL
    return bool(api.SetWindowDisplayAffinity(int(widget.winId()), 0x11))


DEFAULT_KEYS = dict(toggle="F6", hide="F7", refresh="F8", select="Ctrl+F8")
MODS = {"": 0, "Ctrl": 2, "Alt": 1, "Shift": 4, "Ctrl+Alt": 3,
        "Ctrl+Shift": 6, "Alt+Shift": 5, "Ctrl+Alt+Shift": 7}
KEYS = {f"F{i}": 111+i for i in range(1, 25) if i != 12}
KEYS.update({c: ord(c) for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"})


class Hotkeys(QAbstractNativeEventFilter):
    def __init__(self, app, actions, warning, hwnd, bindings=None):
        super().__init__()
        self.recorder = None
        self.app, self.hwnd, self.callbacks = app, hwnd, actions
        self.actions, self.ids, self.bindings = {}, {}, {}
        app.installNativeEventFilter(self)
        for name, default in DEFAULT_KEYS.items():
            value = (bindings or {}).get(name, default)
            if not self.change(name, value):
                warning(f"快捷键 {value} 注册失败，仍可使用面板按钮")

    def change(self, name, value):
        old = self.ids.get(name)
        if old and self.bindings[name] == value:
            return True
        identifier = 101 + list(DEFAULT_KEYS).index(name)
        if old == identifier:
            identifier += len(DEFAULT_KEYS)
        if value:
            mods, _, key = value.rpartition("+")
            if mods not in MODS or key not in KEYS or (not mods and len(key) == 1):
                return False
            if value in self.bindings.values():
                return False
            # Reserve the replacement before releasing the working shortcut.
            try:
                win32gui.RegisterHotKey(self.hwnd, identifier, MODS[mods] | win32con.MOD_NOREPEAT, KEYS[key])
            except pywintypes.error:
                return False
        if old:
            self.release(old)
            del self.ids[name]
        if value:
            self.ids[name] = identifier
            self.actions[identifier] = self.callbacks[name]
        self.bindings[name] = value
        return True

    def nativeEventFilter(self, event_type, message):
        msg = wintypes.MSG.from_address(int(message))
        if msg.message == win32con.WM_HOTKEY and msg.hWnd == self.hwnd and msg.wParam in self.actions:
            # Registered keys arrive as WM_HOTKEY instead of a Qt key press.
            if self.recorder:
                name = next(n for n, identifier in self.ids.items() if identifier == msg.wParam)
                if self.recorder(self.bindings[name]):
                    return True, 0
            self.actions[msg.wParam]()
            return True, 0
        return False, 0

    def release(self, identifier):
        try:
            win32gui.UnregisterHotKey(self.hwnd, identifier)
        except pywintypes.error:
            pass
        del self.actions[identifier]

    def close(self):
        self.app.removeNativeEventFilter(self)
        for identifier in list(self.actions):
            self.release(identifier)
        self.ids.clear()
