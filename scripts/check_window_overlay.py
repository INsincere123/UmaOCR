"""Controlled native-window regression. Moves only its own test window, never the game."""

import ctypes
import json
import logging
import os
import shutil
import sys
import tempfile
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QWidget

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from PySide6.QtGui import QColor, QFont, QPainter

from umaocr.app import EventBus
from umaocr.binding import WindowBinding
from umaocr.capture import DxCapture
from umaocr.core import load_settings
from umaocr.tracking import WindowsProvider
from umaocr.ui import ControlPanel


class Buttons(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint
        )
        self.setGeometry(30, 50, 640, 410)
        self.value = 10
        self.blank = False

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("white"))
        font = QFont("Yu Gothic")
        font.setPixelSize(30)
        painter.setFont(font)
        painter.setPen(QColor("black"))
        pairs = [
            (f"スピードが{self.value}上がった", "スキルPtが100増えた"),
            ("体力が20回復した", "やる気が上がった"),
            ("トレーニングを開始します", "次のレースに進む"),
        ]
        for index, lines in enumerate(pairs):
            top = 10 + index * 130
            painter.drawRect(8, top, 620, 115)
            if not self.blank:
                for row, text in enumerate(lines):
                    painter.drawText(25, top + 45 + row * 42, text)


def main():
    logging.basicConfig(level=logging.INFO)
    app = QApplication([])
    app.setStyle("Fusion")
    report = {
        "provenance": "controlled Qt window, real DXcam/ONNX Runtime/TranslateGemma; does not move/click the game",
        "passed": False,
        "checks": {},
    }
    provider = WindowsProvider()
    report["game_metadata"] = [asdict(value) for value in provider.discover()]
    report["game_acceptance"] = (
        "pending: game dialogue/choices, manual movement, occlusion and gameplay latency; metadata only"
    )
    (ROOT / "reports").mkdir(exist_ok=True)

    def save():
        (ROOT / "reports/window-overlay-integration.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def pump(seconds=0.04):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.005)

    def wait(predicate, timeout=30):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                pump()
                return
            pump()
        raise AssertionError(
            f"timeout: {panel.status_label.text()}; {panel.binding_label.text()}; rows={engine.rows}"
        )

    with tempfile.TemporaryDirectory(prefix="umaocr-window-overlay-") as folder:
        project = Path(folder)
        (project / "config").mkdir()
        shutil.copyfile(
            ROOT / "config/menu_ja_zh.json", project / "config/menu_ja_zh.json"
        )
        config = load_settings()
        config["region"] = None
        config["ignored_regions"] = []
        config["window_binding"].update(enabled=False, relative_roi=None)
        config["ui"].update(display_mode="original", font_px=20)
        bus = EventBus()
        from umaocr.engine import Engine

        engine = Engine(config, bus.event.emit, root=project)
        panel = ControlPanel(config, engine, bus)
        panel.move(800, 40)
        source = Buttons()
        other = QWidget()
        other.setWindowTitle("UmaOCR regression unrelated window")
        other.setGeometry(1600, 900, 220, 100)
        source.setWindowTitle("UmaOCR window-follow test")
        source.show()
        pump()
        source_hwnd = int(source.winId())

        class ControlledProvider(WindowsProvider):
            def snapshot(self, hwnd, pid=None):
                value = super().snapshot(hwnd, pid)
                # The test source and panel share a process. For this fixture,
                # foreground means its exact source HWND, not any Python window.
                return (
                    replace(
                        value,
                        foreground=int(self.api.GetForegroundWindow() or 0)
                        in ({int(hwnd)} | self.companion_windows),
                    )
                    if value
                    else None
                )

            def discover(self, process_name=None):
                value = self.snapshot(source_hwnd, os.getpid())
                return [value] if value else []

        panel.binding = WindowBinding(panel, ControlledProvider())
        config["window_binding"]["enabled"] = True
        panel.binding.poll()

        def activate(widget):
            widget.activateWindow()
            provider.api.SetForegroundWindow.argtypes = [ctypes.c_void_p]
            provider.api.SetForegroundWindow.restype = ctypes.c_int
            provider.api.SetForegroundWindow(int(widget.winId()))
            pump(0.25)

        try:
            engine.start_workers()
            engine.request_model("load")
            wait(lambda: engine.ocr_ready and not engine.connecting, 180)
            report["bootstrap_attempts"] = 1
            if not engine.online:
                # Explicit, bounded fixture retry of the existing reconnect
                # action. Preserve the initial error; do not hide it or change
                # the application's normal request/retry policy.
                report["first_bootstrap_error"] = panel.status_label.text()
                report["bootstrap_attempts"] = 2
                panel.reconnect()
            wait(lambda: engine.online and engine.ocr_ready, 180)
            activate(source)
            panel.toggle_running()
            wait(
                lambda: (
                    len(panel.rows) == 3
                    and all(row["translated"] for row in panel.rows)
                    and panel.original.isVisible()
                ),
                60,
            )
            assert all(len(row["members"]) == 2 for row in panel.rows)
            assert len(panel.original.placed) == 3
            assert int(provider.api.GetForegroundWindow()) == int(source.winId())
            report["checks"][
                "three_grouped_items_at_source_positions_no_focus_steal"
            ] = True
            report["initial_rows"] = [dict(row) for row in engine.rows]
            report["probe"] = [
                dict(key=list(key), passed=result[0], reason=result[1])
                for key, result in panel.probe.results.items()
            ]
            assert all(value[0] for value in panel.probe.results.values())
            report["checks"][
                "actual_capture_exclusion_positive_and_negative_controls"
            ] = True
            # Confirm the real translucent OriginalOverlay as well as the
            # opaque probe widget, comparing an unchanged controlled source.
            panel.guard.stop()
            comparison_capture = DxCapture(engine.region)
            try:
                with_overlay = comparison_capture.grab()
                panel.original.hide()
                pump(0.12)
                without_overlay = comparison_capture.grab()
                assert with_overlay is not None and without_overlay is not None
                difference = np.max(
                    np.abs(
                        with_overlay.astype(np.int16) - without_overlay.astype(np.int16)
                    ),
                    axis=2,
                )
                report["original_overlay_capture_difference"] = float(
                    np.mean(difference > 12)
                )
                assert report["original_overlay_capture_difference"] < 0.0005
            finally:
                comparison_capture.close()
                panel.guard.start(200)
                panel.render_subtitle()
            wait(lambda: panel.original.isVisible())
            report["checks"][
                "actual_translucent_overlay_not_in_capture_no_black_blocks"
            ] = True
            assert (
                panel.original.windowFlags() & Qt.WindowType.WindowTransparentForInput
            )
            # WindowFromPoint confirms native hit testing reaches the test game,
            # not the Chinese overlay. This reads hit testing and sends no input.
            from ctypes import wintypes

            user = ctypes.WinDLL("user32")
            user.WindowFromPoint.argtypes = [wintypes.POINT]
            user.WindowFromPoint.restype = wintypes.HWND
            item = engine.rows[0]["box"]
            region = engine.region
            px = region.monitor[0] + region.crop[0] + (item[0] + item[2]) // 2
            py = region.monitor[1] + region.crop[1] + (item[1] + item[3]) // 2
            from umaocr.windows import physical_coordinates

            @physical_coordinates
            def hit():
                return int(user.WindowFromPoint(wintypes.POINT(px, py)) or 0)

            assert hit() == int(source.winId())
            report["checks"]["native_mouse_hit_passes_to_source"] = True
            rows = [
                (row["id"], row["text_version"], row["translated"])
                for row in engine.rows
            ]
            requests = engine.metrics["model_requests"]
            calls = engine.metrics["ocr_calls"]
            old_session = engine.session
            old_geometry = panel.original.geometry()
            source.move(source.x() + 40, source.y() + 30)
            wait(
                lambda: (
                    panel.original.geometry() != old_geometry
                    and panel.binding.current.client
                    == panel.binding.provider.snapshot(
                        int(source.winId()), os.getpid()
                    ).client
                )
            )
            pump(0.8)
            assert engine.session == old_session
            assert rows == [
                (row["id"], row["text_version"], row["translated"])
                for row in engine.rows
            ]
            assert engine.metrics["model_requests"] == requests
            report["checks"]["move_preserves_ids_translations_and_requests"] = True
            report["move_additional_ocr_tasks"] = engine.metrics["ocr_calls"] - calls
            panel.display_mode.setCurrentIndex(panel.display_mode.findData("fixed"))
            # In normal bound use the user chooses the mode in the panel,
            # then returns to the game before its subtitles can be visible.
            activate(source)
            wait(lambda: panel.subtitle.isVisible() and not panel.original.isVisible())
            panel.display_mode.setCurrentIndex(panel.display_mode.findData("original"))
            activate(source)
            wait(lambda: panel.original.isVisible() and not panel.subtitle.isVisible())
            assert (
                engine.metrics["model_requests"] == requests
                and engine.session == old_session
            )
            report["checks"]["mode_switch_persisted_no_ocr_or_model_reset"] = True
            assert (
                json.loads(
                    (project / "data/user-settings.json").read_text(encoding="utf-8")
                )["ui"]["display_mode"]
                == "original"
            )
            activate(panel)
            wait(lambda: not engine.suspended and panel.original.isVisible())
            panel.table.setFocus()
            pump(0.25)
            assert panel.original.isVisible() and not engine.suspended
            panel.correction.setFocus()
            pump(0.25)
            assert panel.original.isVisible() and not engine.suspended
            assert engine.metrics["model_requests"] == requests
            report["checks"][
                "control_panel_table_and_edit_keep_subtitles_and_capture"
            ] = True
            other.show()
            activate(other)
            wait(
                lambda: (
                    engine.suspended
                    and not panel.original.isVisible()
                    and not panel.subtitle.isVisible()
                )
            )
            calls = engine.metrics["ocr_calls"]
            pump(0.5)
            assert engine.running and engine.metrics["ocr_calls"] == calls
            activate(source)
            wait(
                lambda: (
                    not engine.suspended
                    and engine.display_ready
                    and panel.original.isVisible()
                )
            )
            assert engine.metrics["model_requests"] == requests
            report["checks"]["deactivation_hides_suspends_and_return_revalidates"] = (
                True
            )
            panel.toggle_running()
            activate(panel)
            activate(source)
            assert not engine.running and not panel.original.isVisible()
            panel.toggle_running()
            wait(lambda: panel.original.isVisible())
            report["checks"]["manual_pause_is_not_overridden"] = True
            source.showMinimized()
            wait(lambda: engine.suspended and not panel.original.isVisible())
            source.showNormal()
            activate(source)
            wait(lambda: panel.original.isVisible())
            report["checks"]["minimize_restore"] = True
            engine.set_ignored_regions([(520, 5, 600, 15)])
            wait(lambda: panel.original.isVisible())
            source.resize(660, 430)
            wait(lambda: not engine.manual_boxes and panel.original.isVisible())
            assert engine.session > old_session
            report["checks"]["resize_recalibrates_clears_ignore_reuses_cache"] = True
            calls = engine.metrics["model_requests"]
            panel.toggle_hidden()
            assert not panel.original.isVisible() and engine.running
            panel.toggle_hidden()
            wait(lambda: panel.original.isVisible())
            report["checks"]["hide_show_keeps_processing"] = True
            panel.grab().save(str(ROOT / "reports/window-overlay-panel.png"))
            panel.original.grab().save(str(ROOT / "reports/window-overlay-render.png"))
            # Test overflow without saving this artificial candidate to cache.
            original = engine.rows[0]["translated"]
            engine.rows[0]["translated"] = "很长的说明不能截断数字10或否定条件。" * 100
            engine._publish()
            wait(lambda: len(panel.original.placed) == 3 and panel.original.isVisible())
            assert not panel.subtitle.isVisible()
            assert any(item.item_id == engine.rows[0]["id"] for item in panel.original.placed)
            engine.rows[0]["translated"] = original
            engine._publish()
            wait(lambda: panel.original.isVisible())
            report["checks"][
                "overflow_remains_at_original_position_without_truncation"
            ] = True
            region = engine.region
            key = panel.probe.key(region, panel.binding.current.dpi)
            panel.probe.results[key] = (False, "受控模拟：排除失败")
            panel.render_subtitle()
            assert not panel.original.isVisible() and panel.subtitle.isVisible()
            assert not panel.region_rect().intersects(panel.subtitle.geometry())
            panel.probe.results[key] = (True, "实际截图验证已通过")
            panel.render_subtitle()
            wait(lambda: panel.original.isVisible())
            report["checks"]["exclusion_failure_falls_back_outside_capture"] = True
            assert engine.metrics["model_requests"] == calls
            report["metrics"] = dict(engine.metrics)
            source.close()
            source.destroy()
            wait(
                lambda: (
                    engine.region is None
                    and engine.suspended
                    and not panel.original.isVisible()
                )
            )
            report["checks"]["window_destroy_hides_and_discards_page"] = True
            # Bind the actual game without starting capture or sending input.
            # This establishes discovery/coordinates and loss-of-focus state,
            # not actual dialogue/choice overlay acceptance.
            engine.set_running(False)
            config["window_binding"]["relative_roi"] = None
            config["region"] = None
            panel.binding = WindowBinding(panel, provider)
            panel.binding.poll()
            actual = panel.binding.current
            report["game_binding"] = {
                "detected": actual is not None,
                "snapshot": asdict(actual) if actual else None,
                "suspended": engine.suspended,
                "manual_pause_preserved": not engine.running and not engine.force,
                "region": asdict(engine.region) if engine.region else None,
                "captured_game_frames": 0,
            }
            if actual:
                assert not engine.running and not engine.force
                if not actual.foreground:
                    assert engine.suspended
            report["passed"] = True
        except Exception:
            import traceback

            report["error"] = traceback.format_exc()
            raise
        finally:
            panel.close()
            try:
                wait(lambda: panel.shutdown_complete, 30)
                report["shutdown"] = panel.shutdown_report
                report["probe_worker_stopped"] = (
                    not getattr(panel.probe, "worker", None)
                    or not panel.probe.worker.is_alive()
                )
                report["capture_handles_released"] = not DxCapture._cameras
            finally:
                other.close()
                source.close()
                save()
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
