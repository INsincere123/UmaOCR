"""Read the currently visible game; never sends game input or moves its window.

Shows the real application with isolated settings/cache for a bounded manual
focus/click check. Reports are local; close the panel to end early.
"""

import argparse
import json
import logging
import shutil
import sqlite3
import sys
import tempfile
import time
from contextlib import closing
from dataclasses import asdict
from pathlib import Path

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from umaocr import ui
from umaocr.app import EventBus
from umaocr.core import load_settings
from umaocr.engine import Engine
from umaocr.ui import ControlPanel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--click-check", action="store_true")
    parser.add_argument("--duration", type=float, default=300)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    app = QApplication([])
    app.setStyle("Fusion")
    reports = ROOT / "reports"
    reports.mkdir(exist_ok=True)
    output = reports / "game-overlay-live.json"
    started = time.monotonic()
    history = []
    with tempfile.TemporaryDirectory(prefix="umaocr-game-overlay-") as folder:
        project = Path(folder)
        (project / "config").mkdir()
        (project / "data").mkdir()
        shutil.copyfile(
            ROOT / "config/menu_ja_zh.json", project / "config/menu_ja_zh.json"
        )
        for name in ("model-info.json", "term-overrides.json"):
            if (ROOT / "data" / name).is_file():
                shutil.copyfile(ROOT / "data" / name, project / "data" / name)
        source = ROOT / "data/translations.sqlite3"
        if source.is_file():
            with closing(
                sqlite3.connect(f"{source.as_uri()}?mode=ro", uri=True)
            ) as old:
                with closing(
                    sqlite3.connect(project / "data/translations.sqlite3")
                ) as new:
                    old.backup(new)
        config = load_settings()
        config["ui"].update(
            display_mode="original", locked=False, overlay_geometry=[0, 650, 600, 260]
        )
        config["window_binding"]["enabled"] = True
        bus = EventBus()
        engine = Engine(config, bus.event.emit, root=project)
        if args.click_check:
            capture_exclusion = ui.exclude_capture
            # Expose only this outside-ROI test subtitle to desktop observation.
            # Normal application windows retain their capture exclusion.
            ui.exclude_capture = lambda widget: (
                False if isinstance(widget, ui.Subtitle) else capture_exclusion(widget)
            )
        panel = ControlPanel(config, engine, bus)
        panel.subtitle.setWindowTitle("UmaOCR 固定字幕点击测试")
        panel.setWindowTitle("UmaOCR · 游戏覆盖实测")
        panel.move(0, 0)
        panel.resize(800, 620)
        engine.start_workers()
        engine.request_model("load")
        engine.set_running(True)
        previous = None
        panel_hwnd = int(panel.winId())
        subtitle_hwnd = int(panel.subtitle.winId())

        def snapshot():
            nonlocal previous, panel_hwnd, subtitle_hwnd
            if not panel.closing:
                panel_hwnd = int(panel.winId())
                subtitle_hwnd = int(panel.subtitle.winId())
            native = panel.binding.provider
            current = panel.binding.current
            state = {
                "seconds": round(time.monotonic() - started, 2),
                "foreground_hwnd": int(native.api.GetForegroundWindow() or 0),
                "game": asdict(current) if current else None,
                "suspended": engine.suspended,
                "running": engine.running,
                "ready": engine.ocr_ready and engine.online,
                "model_state": engine.model_state,
                "translation_info": dict(getattr(engine.translator, "info", {})),
                "original_visible": panel.original.isVisible(),
                "fixed_visible": panel.subtitle.isVisible(),
                "mode": config["ui"]["display_mode"],
                "placed_ids": [item.item_id for item in panel.original.placed],
                "reason": panel.original_reason,
                "status": panel.status_label.text(),
                "metrics": dict(engine.metrics),
            }
            token = (
                state["foreground_hwnd"],
                state["suspended"],
                state["original_visible"],
                state["fixed_visible"],
                state["mode"],
                len(state["placed_ids"]),
            )
            if token != previous:
                history.append(state)
                previous = token
            result = {
                "provenance": "live Steam game, configured window capture/OCR/llama.cpp; no game input",
                "state": state,
                "history": history,
                "rows": engine.rows,
                "placements": [
                    {
                        "id": item.item_id,
                        "rect": item.rect.getRect(),
                        "font_px": item.font_px,
                    }
                    for item in panel.original.placed
                ],
                "overlay_geometry": panel.original.geometry().getRect(),
                "subtitle_hwnd": subtitle_hwnd,
                "panel_hwnd": panel_hwnd,
                "probe": [
                    dict(passed=value[0], reason=value[1])
                    for value in panel.probe.results.values()
                ],
                "shutdown": panel.shutdown_report,
            }
            for child_log in (project / "logs").glob("llama-*.log"):
                shutil.copyfile(child_log, reports / child_log.name)
            output.write_text(
                json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            if panel.original.isVisible():
                panel.original.grab().save(str(reports / "game-overlay-render.png"))
            if time.monotonic() - started > args.duration and not panel.closing:
                panel.close()

        timer = QTimer()
        timer.timeout.connect(snapshot)
        timer.start(500)
        QTimer.singleShot(int(args.duration * 1000), panel.close)
        try:
            app.exec()
        finally:
            try:
                snapshot()
            finally:
                engine.shutdown(stop_service=True)


if __name__ == "__main__":
    main()
