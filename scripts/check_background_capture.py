"""Real HWND capture on controlled windows; no game inputs or llama.cpp requests."""

import argparse
import datetime as dt
import json
import os
import sys
import time
from ctypes import wintypes
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import QApplication, QWidget

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from umaocr.tracking import WindowsProvider, resolve_region
from umaocr.window_capture import WgcCapture


class Target(QWidget):
    def __init__(self):
        super().__init__()
        self.tick = 0
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update)
        self.timer.start(100)

    def paintEvent(self, event):
        self.tick += 1
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(0, 220, 0))
        p.fillRect(0, 0, 20, self.height(), QColor(220, 0, 0))
        p.fillRect(self.width() - 20, 0, 20, self.height(), QColor(0, 0, 220))
        p.fillRect(30, 30, 12, 12, QColor(self.tick % 255, 0, 0))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--game", action="store_true", help="Read-only game HWND probe; never activate/minimize the game")
    args = parser.parse_args()
    app = QApplication.instance() or QApplication([])
    output = ROOT / "reports/background-capture" / dt.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output.mkdir(parents=True)
    provider = WindowsProvider()
    report = {"scope": "actual game HWND, no OCR/translation" if args.game else "controlled native HWND, not game acceptance",
              "phases": [], "passed": False}
    source, cover, capture = None, None, None

    def save():
        (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    def pump(seconds=.3):
        until = time.monotonic() + seconds
        while time.monotonic() < until:
            app.processEvents()
            time.sleep(.01)

    def open_capture(snapshot):
        region = resolve_region((0, 0, 1, 1), snapshot.client, provider.monitors())
        return WgcCapture(region, snapshot)

    def sample(label, hwnd, pid, controlled=True):
        nonlocal capture
        snapshot = provider.snapshot(hwnd, pid)
        if capture is None:
            capture = open_capture(snapshot)
        frame = None
        old_sequence = capture.sequence
        deadline = time.monotonic() + 16
        while frame is None and time.monotonic() < deadline:
            app.processEvents()
            frame = capture.grab()
            time.sleep(.05)
        if frame is None:
            raise RuntimeError("No WGC frame")
        # Wait for a post-transition callback so an old successful sample cannot
        # masquerade as a new occlusion/resize result. Repaint the test source.
        if controlled:
            source.update()
            deadline = time.monotonic() + 5
            while capture.sequence <= old_sequence + 1 and time.monotonic() < deadline:
                pump(.1)
                newer = capture.grab()
                if newer is not None:
                    frame = newer
        from PIL import Image
        Image.fromarray(frame).save(output / f"{label}.png")
        center = np.median(frame[frame.shape[0] // 4:frame.shape[0] * 3 // 4,
                                 frame.shape[1] // 4:frame.shape[1] * 3 // 4], axis=(0, 1))
        passed = bool(np.max(np.abs(center - (0, 220, 0))) < 5) if controlled else True
        if controlled:
            passed &= bool(np.max(np.abs(np.median(frame[:, :10], axis=(0, 1)) - (220, 0, 0))) < 5)
            passed &= bool(np.max(np.abs(np.median(frame[:, -10:], axis=(0, 1)) - (0, 0, 220))) < 5)
        occlusion = {}
        if controlled and label in ("partial-occlusion", "full-occlusion"):
            api = provider.api
            api.WindowFromPoint.argtypes = [wintypes.POINT]
            api.WindowFromPoint.restype = wintypes.HWND
            x, y, right, bottom = snapshot.client
            at_center = int(api.WindowFromPoint(wintypes.POINT((x + right) // 2, (y + bottom) // 2)) or 0)
            occlusion["cover_at_client_center"] = at_center == int(cover.winId())
            passed &= occlusion["cover_at_client_center"]
            if label == "full-occlusion":
                cx, cy, cr, cb = provider.snapshot(int(cover.winId()), pid).client
                occlusion["cover_contains_client"] = cx <= x and cy <= y and cr >= right and cb >= bottom
                passed &= occlusion["cover_contains_client"]
        report["phases"].append({"label": label, "shape": list(frame.shape), "client": snapshot.client,
                                 "foreground": snapshot.foreground, "center_rgb": center.tolist(),
                                 "target_is_foreground_hwnd": int(provider.api.GetForegroundWindow() or 0) == hwnd,
                                 "sequence": capture.sequence, "passed": passed, **occlusion})
        save()

    try:
        if args.game:
            candidates = provider.discover()
            if len(candidates) != 1 or candidates[0].minimized:
                raise RuntimeError("需要唯一一个未最小化的游戏窗口")
            value = candidates[0]
            sample("game-observed", value.hwnd, value.pid, False)
            report["passed"] = True
        else:
            source = Target()
            source.setWindowTitle("UmaOCR background capture target")
            source.setGeometry(120, 100, 480, 300)
            source.show()
            source.raise_()
            source.activateWindow()
            pump()
            hwnd, pid = int(source.winId()), os.getpid()
            sample("front", hwnd, pid)
            cover = QWidget()
            cover.setWindowTitle("UmaOCR capture occluder")
            cover.setWindowFlags(Qt.WindowType.Window | Qt.WindowType.WindowStaysOnTopHint)
            cover.setStyleSheet("background: rgb(230,0,230)")
            cover.setGeometry(350, 160, 400, 250)
            cover.show()
            cover.raise_()
            cover.activateWindow()
            pump()
            sample("partial-occlusion", hwnd, pid)
            cover.setGeometry(80, 60, 650, 440)
            pump()
            sample("full-occlusion", hwnd, pid)
            source.showMinimized()
            pump()
            try:
                capture.grab()
                rejected = False
            except ValueError:
                rejected = True
            report["phases"].append({"label": "minimized-no-frame", "passed": rejected})
            capture.close()
            capture = None
            source.showNormal()
            pump()
            sample("restored", hwnd, pid)
            capture.close()
            capture = None
            source.resize(600, 350)
            pump()
            sample("resized", hwnd, pid)
            generation = capture.generation
            source.move(160, 120)
            pump()
            moved = provider.snapshot(hwnd, pid)
            region = resolve_region((0, 0, 1, 1), moved.client, provider.monitors())
            capture.update_target(region, moved)
            sample("moved", hwnd, pid)
            report["phases"].append({"label": "move-kept-session", "passed": generation == capture.generation})
            source.timer.stop()
            pump(.8)
            capture.grab()
            pump(.5)
            first = capture.grab()
            sequence = capture.sequence
            pump(.5)
            second = capture.grab()
            report["phases"].append({"label": "static-surface", "passed": bool(
                first is not None and second is not None and np.array_equal(first, second)
                and capture.sequence == sequence)})
            report["passed"] = all(value["passed"] for value in report["phases"])
    except Exception as error:
        report["error"] = str(error)
        raise
    finally:
        if capture:
            child_pid = capture.process.pid
            capture.close()
            report["child_pid"] = child_pid
            report["child_exit_code"] = capture.process.poll()
        for widget in (cover, source):
            if widget:
                widget.close()
        save()
        print(output, flush=True)
    return int(not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
