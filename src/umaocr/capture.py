import threading
import time

import pywintypes
import win32api
import win32con

from .core import Region
from .windows import physical_coordinates


@physical_coordinates
def monitor_for_window(hwnd):
    try:
        info = win32api.GetMonitorInfo(win32api.MonitorFromWindow(hwnd, win32con.MONITOR_DEFAULTTONEAREST))
        return info["Device"], info["Monitor"]
    except pywintypes.error as error:
        raise OSError(0, error.strerror, None, error.winerror) from None


def native_screen_name(screen):
    from PySide6.QtGui import QWindow

    probe = QWindow()
    probe.setScreen(screen)
    probe.setGeometry(screen.geometry().adjusted(5, 5, -5, -5))
    probe.create()
    try:
        return monitor_for_window(int(probe.winId()))[0]
    finally:
        probe.destroy()


@physical_coordinates
def native_monitors():
    result = {}
    try:
        for handle, _, _ in win32api.EnumDisplayMonitors():
            try:
                info = win32api.GetMonitorInfo(handle)
            except pywintypes.error:
                continue  # A display may disappear during enumeration.
            result[info["Device"]] = info["Monitor"]
    except pywintypes.error as error:
        raise OSError(0, error.strerror, None, error.winerror) from None
    return result


class DxCapture:
    _lock = threading.RLock()
    _cameras = {}

    def __init__(self, region: Region):
        import dxcam

        region.validate()
        if native_monitors().get(region.screen) != tuple(region.monitor):
            raise ValueError("显示器尺寸或位置已变化，请重新框选")
        # DXcam is pinned to 0.3.0. Discovery is isolated here to avoid parsing human-readable output_info.
        factory = getattr(dxcam, "__factory")
        selected = None
        for device_idx, outputs in enumerate(factory.outputs):
            for output_idx, output in enumerate(outputs):
                if output.devicename == region.screen:
                    selected = (device_idx, output_idx)
        if selected is None:
            raise ValueError("DXcam 找不到所选显示器，请重新框选")
        self.region = region
        # DXcam itself owns one camera per output. Count references by that
        # identity, including across geometry changes, to avoid double release.
        self.key = selected
        self.closed = False
        with self._lock:
            if self.key not in self._cameras:
                self._cameras[self.key] = [
                    dxcam.create(
                        device_idx=selected[0],
                        output_idx=selected[1],
                        output_color="RGB",
                    ),
                    0,
                ]
            entry = self._cameras[self.key]
            self.camera = entry[0]
            entry[1] += 1
        self.started = time.monotonic()
        self.received = False

    def grab(self):
        if native_monitors().get(self.region.screen) != tuple(self.region.monitor):
            raise ValueError("显示器配置已变化，已暂停，请重新框选")
        with self._lock:
            if self.closed:
                raise RuntimeError("捕获对象已关闭")
            frame = self.camera.grab(
                region=tuple(self.region.crop), new_frame_only=False
            )
            if frame is not None:
                frame = frame.copy()
        if frame is not None:
            self.received = True
        elif not self.received and time.monotonic() - self.started > 3:
            raise RuntimeError(
                "DXcam 没有收到画面，请唤醒显示器并重试；暂不支持的显示模式请改用窗口化"
            )
        return frame

    def close(self):
        with self._lock:
            if not self.closed:
                self.closed = True
                entry = self._cameras[self.key]
                entry[1] -= 1
                if not entry[1]:
                    self.camera.release()
                    del self._cameras[self.key]

    def update_region(self, region):
        region.validate()
        if (region.screen, region.monitor) != (self.region.screen, self.region.monitor):
            raise ValueError("显示器变化需要重新建立捕获")
        self.region = region
