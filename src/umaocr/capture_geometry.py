"""Native window/client rectangles, usable by the isolated WGC interpreter."""

import ctypes
from ctypes import wintypes


def window_surface(hwnd, pid):
    api = ctypes.WinDLL("user32", use_last_error=True)
    api.SetThreadDpiAwarenessContext.argtypes = [ctypes.c_void_p]
    api.SetThreadDpiAwarenessContext.restype = ctypes.c_void_p
    previous = api.SetThreadDpiAwarenessContext(ctypes.c_void_p(-4))
    try:
        for name in ("IsWindow", "IsIconic", "IsWindowVisible"):
            getattr(api, name).argtypes = [wintypes.HWND]
        api.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
        owner = wintypes.DWORD()
        api.GetWindowThreadProcessId(hwnd, ctypes.byref(owner))
        if not api.IsWindow(hwnd) or owner.value != pid:
            raise ValueError("目标游戏窗口已关闭或替换")
        if api.IsIconic(hwnd) or not api.IsWindowVisible(hwnd):
            raise ValueError("目标游戏最小化或不可见")
        api.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
        api.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
        api.ClientToScreen.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.POINT)]
        client, outer, origin = wintypes.RECT(), wintypes.RECT(), wintypes.POINT()
        if not (api.GetClientRect(hwnd, ctypes.byref(client))
                and api.ClientToScreen(hwnd, ctypes.byref(origin))
                and api.GetWindowRect(hwnd, ctypes.byref(outer))):
            raise ctypes.WinError(ctypes.get_last_error())
        dwm = ctypes.WinDLL("dwmapi")
        dwm.DwmGetWindowAttribute.argtypes = [wintypes.HWND, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD]
        extended, cloaked = wintypes.RECT(), wintypes.DWORD()
        dwm.DwmGetWindowAttribute(hwnd, 14, ctypes.byref(cloaked), ctypes.sizeof(cloaked))
        if cloaked.value:
            raise ValueError("目标游戏窗口不可见")
        bounds = [(outer.left, outer.top, outer.right, outer.bottom)]
        if dwm.DwmGetWindowAttribute(hwnd, 9, ctypes.byref(extended), ctypes.sizeof(extended)) == 0:
            bounds.append((extended.left, extended.top, extended.right, extended.bottom))
        box = (origin.x, origin.y, origin.x + client.right, origin.y + client.bottom)
        return box, bounds
    finally:
        if previous:
            api.SetThreadDpiAwarenessContext(previous)


def client_crop(size, client, surfaces):
    """Match an exact WGC surface size; never infer offsets by centering."""
    width, height = size
    matches = set()
    for a, b, c, d in [client, *surfaces]:
        if (c - a, d - b) != (width, height):
            continue
        x, y, right, bottom = client
        crop = (x - a, y - b, right - a, bottom - b)
        if 0 <= crop[0] < crop[2] <= width and 0 <= crop[1] < crop[3] <= height:
            matches.add(crop)
    if len(matches) != 1:
        raise ValueError("WGC 表面与客户区尺寸无法准确对应，已停止捕获")
    return matches.pop()
