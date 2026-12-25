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


class Hotkeys(QAbstractNativeEventFilter):
    def __init__(self, app, actions, warning):
        super().__init__()
        self.actions = {}
        for identifier, modifiers, key, name, action in [
            (101, 0, 0x77, "F8", actions["toggle"]),
            (102, 0, 0x78, "F9", actions["hide"]),
            (103, 0, 0x79, "F10", actions["refresh"]),
            (104, 2, 0x77, "Ctrl+F8", actions["select"]),
        ]:
            try:
                win32gui.RegisterHotKey(None, identifier, modifiers | win32con.MOD_NOREPEAT, key)
            except pywintypes.error:
                warning(f"快捷键 {name} 注册失败，仍可使用面板按钮")
            else:
                self.actions[identifier] = action
        self.app = app
        app.installNativeEventFilter(self)

    def nativeEventFilter(self, event_type, message):
        msg = wintypes.MSG.from_address(int(message))
        if msg.message == win32con.WM_HOTKEY and msg.wParam in self.actions:
            self.actions[msg.wParam]()
            return True, 0
        return False, 0

    def close(self):
        self.app.removeNativeEventFilter(self)
        for identifier in self.actions:
            try:
                win32gui.UnregisterHotKey(None, identifier)
            except pywintypes.error:
                pass
        self.actions.clear()
