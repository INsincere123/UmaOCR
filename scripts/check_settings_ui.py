"""Explicit native settings UI QA; synthetic windows, no models or game capture.

QT_SCALE_FACTOR is process-local. Run separately with each desired effective DPR.
This check shows windows and captures only a small crop over a synthetic green base.
"""

import argparse
import ctypes
import json
import shutil
import sys
import tempfile
import time
from ctypes import wintypes
from pathlib import Path

import dxcam
import numpy as np
from PySide6.QtWidgets import QApplication, QWidget

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from umaocr.app import EventBus
from umaocr.core import load_settings
from umaocr.engine import Engine
from umaocr.tracking import WindowsProvider
from umaocr.ui import ControlPanel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", default="native")
    parser.add_argument("--layout-only", action="store_true", help="Render layouts without foreground or DXcam checks")
    args = parser.parse_args()
    if not args.label.replace("-", "").isalnum():
        raise ValueError("Use a short alphanumeric label")
    output = ROOT / "reports" / f"settings-ui-{args.label}"
    output.mkdir(parents=True, exist_ok=True)
    app = QApplication([])
    app.setStyle("Fusion")

    def pump(seconds=0.2):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.01)

    report = {"provenance": "native Qt UI, process-local scaling, controlled DXcam crop; no game/model validation"}
    camera = None
    with tempfile.TemporaryDirectory(prefix="umaocr-settings-") as directory:
        root = Path(directory)
        (root / "config").mkdir()
        shutil.copy(ROOT / "config/menu_ja_zh.json", root / "config")
        config = load_settings()
        config["region"] = None
        config["window_binding"]["enabled"] = False
        bus = EventBus()
        engine = Engine(config, bus.event.emit, root=root)
        panel = ControlPanel(config, engine, bus)
        panel.guard.stop()
        base = QWidget()
        settings = panel.settings_dialog
        try:
            pump()
            report["effective_dpr"] = panel.devicePixelRatioF()
            report["main_logical_size"] = [panel.width(), panel.height()]
            panel.grab().save(str(output / "main.png"))
            panel.open_settings()
            panel.guard.stop()
            pump()
            report["settings_logical_size"] = [settings.width(), settings.height()]
            for index in range(settings.tabs.count()):
                settings.tabs.setCurrentIndex(index)
                pump()
                settings.grab().save(str(output / f"page-{index}.png"))
            assert engine.translator is None and engine.model_commands.empty()
            report["no_model_operations"] = True
            if args.layout_only:
                report["provenance"] = "native Qt widget rendering only; no foreground, DXcam, game or model validation"
                engine.correct("スペシャルウィークが来た", "特别周来了")
                engine.edit_dictionary("terms", "save", "スペシャルウィーク",
                                      {"ja": "スペシャルウィーク", "zh": "小特"},
                                      engine.dictionaries.revision())
                panel.dictionary_dialog.open()
                for index, page in enumerate(panel.dictionary_dialog.pages):
                    panel.dictionary_dialog.tabs.setCurrentIndex(index)
                    deadline = time.monotonic() + 5
                    while panel.dictionary_dialog.busy and time.monotonic() < deadline:
                        pump(0.02)
                    assert not panel.dictionary_dialog.busy
                    if index == 0:
                        page.search.setText("スペシャルウィーク")
                        page.table.selectRow(0)
                    pump()
                    panel.dictionary_dialog.grab().save(str(output / f"dictionary-{index}.png"))
                panel.correction_dialog.open("スペシャルウィーク")
                while panel.correction_dialog.busy and time.monotonic() < deadline:
                    pump(0.02)
                panel.correction_dialog.table.selectRow(0)
                while panel.correction_dialog.busy and time.monotonic() < deadline:
                    pump(0.02)
                assert panel.correction_dialog.current and panel.correction_dialog.current["needs_review"]
                pump()
                panel.correction_dialog.grab().save(str(output / "corrections.png"))
                report["management_layouts"] = True
                return
            area = app.primaryScreen().availableGeometry()
            base.setStyleSheet("background: rgb(0,220,0)")
            base.setGeometry(area.x() + 20, area.y() + 20, settings.width() + 100, settings.height() + 100)
            base.show()
            settings.move(area.x() + 60, area.y() + 60)
            settings.show()
            settings.raise_()
            settings.activateWindow()
            pump(0.5)
            provider = WindowsProvider()
            provider.api.SetForegroundWindow.argtypes = [wintypes.HWND]
            provider.api.SetForegroundWindow.restype = wintypes.BOOL
            report["foreground_activation_accepted"] = bool(provider.api.SetForegroundWindow(int(settings.winId())))
            pump(0.2)
            provider.set_companion_windows([int(settings.winId())], 424242)
            report["settings_retains_foreground"] = provider.is_foreground(424242)
            api = ctypes.WinDLL("user32", use_last_error=True)
            api.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
            api.GetWindowRect.restype = wintypes.BOOL
            api.SetWindowDisplayAffinity.argtypes = [wintypes.HWND, wintypes.DWORD]
            api.SetWindowDisplayAffinity.restype = wintypes.BOOL
            rect = wintypes.RECT()
            if not api.GetWindowRect(int(settings.winId()), ctypes.byref(rect)):
                raise ctypes.WinError(ctypes.get_last_error())
            x, y = (rect.left + rect.right) // 2, (rect.top + rect.bottom) // 2
            camera = dxcam.create(output_color="RGB")

            def grab():
                for _ in range(30):
                    frame = camera.grab(region=(x - 20, y - 20, x + 20, y + 20))
                    if frame is not None:
                        return np.median(frame, axis=(0, 1)).tolist()
                    pump(0.05)
                raise RuntimeError("DXcam produced no frame")

            if not api.SetWindowDisplayAffinity(int(settings.winId()), 0):
                raise ctypes.WinError(ctypes.get_last_error())
            pump(0.4)
            report["included_rgb"] = grab()
            report["exclude_api_success"] = bool(api.SetWindowDisplayAffinity(int(settings.winId()), 0x11))
            pump(0.5)
            report["excluded_rgb"] = grab()
            before, after = report["included_rgb"], report["excluded_rgb"]
            report["dxcam_settings_exclusion"] = before[1] < 180 and after[0] < 80 and after[1] > 180 and after[2] < 80
            report["foreground_check"] = "passed" if report["settings_retains_foreground"] else "not verified: controlled settings window did not receive foreground"
            report["management"] = {}
            settings.hide()
            engine.correct("スペシャルウィークが来た", "特别周来了")
            engine.edit_dictionary("terms", "save", "スペシャルウィーク",
                                  {"ja": "スペシャルウィーク", "zh": "小特"},
                                  engine.dictionaries.revision())
            for name, dialog in (("dictionary", panel.dictionary_dialog), ("corrections", panel.correction_dialog)):
                dialog.open()
                deadline = time.monotonic() + 5
                while dialog.busy and time.monotonic() < deadline:
                    pump(0.02)
                assert not dialog.busy, name
                dialog.move(area.x() + 60, area.y() + 60)
                base.resize(dialog.width() + 100, dialog.height() + 100)
                dialog.raise_()
                provider.api.SetForegroundWindow(int(dialog.winId()))
                pump(0.2)
                provider.set_companion_windows([int(dialog.winId())], 424242)
                result = {"foreground": provider.is_foreground(424242),
                          "logical_size": [dialog.width(), dialog.height()]}
                if name == "dictionary":
                    for index, page in enumerate(dialog.pages):
                        dialog.tabs.setCurrentIndex(index)
                        while dialog.busy and time.monotonic() < deadline:
                            pump(0.02)
                        pump()
                        dialog.grab().save(str(output / f"dictionary-{index}.png"))
                        assert page.ja.width() >= 160
                else:
                    dialog.search.setText("スペシャルウィーク")
                    dialog.refresh()
                    while dialog.busy and time.monotonic() < deadline:
                        pump(0.02)
                    dialog.table.selectRow(0)
                    while dialog.busy and time.monotonic() < deadline:
                        pump(0.02)
                    pump()
                    dialog.grab().save(str(output / "corrections.png"))
                    assert dialog.current and dialog.current["needs_review"]
                if not api.GetWindowRect(int(dialog.winId()), ctypes.byref(rect)):
                    raise ctypes.WinError(ctypes.get_last_error())
                x, y = (rect.left + rect.right) // 2, (rect.top + rect.bottom) // 2
                api.SetWindowDisplayAffinity(int(dialog.winId()), 0)
                pump(0.3)
                result["included_rgb"] = grab()
                result["exclude_api"] = bool(api.SetWindowDisplayAffinity(int(dialog.winId()), 0x11))
                pump(0.3)
                result["excluded_rgb"] = grab()
                before, after = result["included_rgb"], result["excluded_rgb"]
                result["dxcam_exclusion"] = (before[0] > 80 or before[2] > 80) and after[0] < 80 and after[1] > 180 and after[2] < 80
                report["management"][name] = result
                dialog.close()
            assert engine.translator is None and engine.model_commands.empty()
            settings.reject()
            assert not settings.isVisible()
            panel.open_settings()
            assert panel.settings_dialog is settings and settings.isVisible()
            report["reopen_same_instance"] = True
            assert report["dxcam_settings_exclusion"] and all(
                result["dxcam_exclusion"] for result in report["management"].values()), report
        finally:
            if camera:
                camera.release()
            settings.close()
            base.close()
            panel.close()
            pump()
            if hasattr(panel, "shutdown_thread"):
                panel.shutdown_thread.join(3)
                pump()
            report["shutdown"] = panel.shutdown_report
            (output / "result.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
