"""Controlled Qt windows test; does not claim compatibility with the game."""

import ctypes
import json
import subprocess
import time
import traceback
from ctypes import wintypes
from pathlib import Path

import dxcam
import numpy as np
from PIL import Image
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import QApplication, QWidget

ROOT = Path(__file__).resolve().parents[1]
user32 = ctypes.WinDLL("user32", use_last_error=True)
user32.GetWindowLongPtrW.argtypes = [wintypes.HWND, ctypes.c_int]
user32.GetWindowLongPtrW.restype = ctypes.c_ssize_t
user32.SetWindowDisplayAffinity.argtypes = [wintypes.HWND, wintypes.DWORD]
user32.SetWindowDisplayAffinity.restype = wintypes.BOOL
user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
user32.GetWindowRect.restype = wintypes.BOOL
user32.WindowFromPoint.argtypes = [wintypes.POINT]
user32.WindowFromPoint.restype = wintypes.HWND


def main():
    (ROOT / "reports").mkdir(exist_ok=True)
    app = QApplication([])
    base = QWidget()
    base.setWindowTitle("UmaOCR controlled capture probe")
    base.setWindowFlags(
        Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint
    )
    base.setStyleSheet("background: rgb(0,220,0);")
    area = app.primaryScreen().availableGeometry()
    base.setGeometry(area.x() + 80, area.y() + 80, 500, 300)
    base.show()

    class ProbeOverlay(QWidget):
        def paintEvent(self, event):
            painter = QPainter(self)
            painter.fillRect(self.rect(), QColor(255, 0, 255))

    overlay = ProbeOverlay()
    overlay.setWindowFlags(
        Qt.WindowType.FramelessWindowHint
        | Qt.WindowType.WindowStaysOnTopHint
        | Qt.WindowType.Tool
        | Qt.WindowType.WindowTransparentForInput
    )
    overlay.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
    overlay.setStyleSheet("background: rgb(255,0,255);")
    overlay.setGeometry(area.x() + 200, area.y() + 160, 160, 100)
    overlay.show()
    camera = None

    def pump(seconds=0.5):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.01)

    try:
        pump()
        base_hwnd, overlay_hwnd = int(base.winId()), int(overlay.winId())
        rect = wintypes.RECT()
        if not user32.GetWindowRect(overlay_hwnd, ctypes.byref(rect)):
            raise ctypes.WinError(ctypes.get_last_error())
        point = wintypes.POINT(
            (rect.left + rect.right) // 2, (rect.top + rect.bottom) // 2
        )
        style = user32.GetWindowLongPtrW(overlay_hwnd, -20)
        report = {
            "provenance": "controlled synthetic Qt windows; game validation not performed",
            "topmost": bool(style & 0x8),
            "transparent_style": bool(style & 0x20),
            "hit_test_pass_through": user32.WindowFromPoint(point) == base_hwnd,
        }

        def grab(name):
            # Save only a crop inside the synthetic overlay; never store the desktop frame.
            started = time.perf_counter()
            frame = None
            for _ in range(20):
                frame = camera.grab(
                    region=(point.x - 20, point.y - 20, point.x + 20, point.y + 20)
                )
                if frame is not None:
                    break
                pump(0.05)
            if frame is None:
                raise RuntimeError("DXcam produced no frame")
            Image.fromarray(frame).save(ROOT / "reports" / f"overlay-{name}.png")
            return {
                "median_rgb": np.median(frame, axis=(0, 1)).tolist(),
                "capture_ms": round((time.perf_counter() - started) * 1000, 2),
            }

        report["dxcam_overlay_exclusion_verified"] = False
        try:
            camera = dxcam.create(output_color="RGB")
            report["dxcam_visible_overlay"] = grab("included")
            excluded = user32.SetWindowDisplayAffinity(overlay_hwnd, 0x11)
            report["exclude_api_success"] = bool(excluded)
            report["exclude_api_error"] = ctypes.get_last_error() if not excluded else 0
            pump(0.8)
            report["dxcam_excluded_overlay"] = grab("excluded")
            before = report["dxcam_visible_overlay"]["median_rgb"]
            after = report["dxcam_excluded_overlay"]["median_rgb"]
            report["dxcam_overlay_exclusion_verified"] = (
                before[0] > 180
                and before[1] < 80
                and before[2] > 180
                and after[0] < 80
                and after[1] > 180
                and after[2] < 80
            )
            report["dxcam_status"] = (
                "passed" if report["dxcam_overlay_exclusion_verified"] else "failed"
            )
        except Exception:
            report["dxcam_status"] = "failed"
            report["dxcam_error"] = traceback.format_exc()
        finally:
            if camera:
                camera.release()
                camera = None
        # A DXcam failure must not skip the independent WGC process.
        # Keep processing Qt messages while a separate environment captures the base window.
        wgc_report = ROOT / "reports" / "wgc-probe.json"
        wgc_report.unlink(missing_ok=True)
        (ROOT / "logs").mkdir(exist_ok=True)
        with (ROOT / "logs" / "wgc-probe.log").open("w", encoding="utf-8") as log:
            process = subprocess.Popen(
                [
                    str(ROOT / ".venv-wgc" / "Scripts" / "python.exe"),
                    str(ROOT / "scripts" / "wgc_probe.py"),
                    "--hwnd",
                    str(base_hwnd),
                    "--output",
                    str(wgc_report),
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            deadline = time.monotonic() + 25
            while process.poll() is None and time.monotonic() < deadline:
                pump(0.05)
            if process.poll() is None:
                process.kill()
                process.wait()
                report["wgc"] = {
                    "passed": False,
                    "error": "timeout; see logs/wgc-probe.log",
                }
            elif process.returncode:
                report["wgc"] = {
                    "passed": False,
                    "error": f"probe exited {process.returncode}; see logs/wgc-probe.log",
                }
            else:
                report["wgc"] = json.loads(wgc_report.read_text(encoding="utf-8"))
        report["wgc"]["scope"] = (
            "target window pixels; monitor capture, overlay exclusion and game compatibility not validated by this WGC probe"
        )
        report["passed"] = all(
            (
                report["topmost"],
                report["transparent_style"],
                report["hit_test_pass_through"],
                report["dxcam_overlay_exclusion_verified"],
                report["wgc"]["passed"],
            )
        )
        (ROOT / "reports" / "capture-overlay.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        print(json.dumps(report, indent=2))
        return int(not report["passed"])
    finally:
        if camera is not None:
            camera.release()
        overlay.close()
        base.close()
        app.processEvents()


if __name__ == "__main__":
    raise SystemExit(main())
