"""Controlled-window integration check of the actual MVP; never a game acceptance test."""

import argparse
import ctypes
import json
import logging
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QColor, QFont, QImage, QPainter
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QWidget

from umaocr.app import EventBus
from umaocr.core import TextLine, load_settings
from umaocr.engine import Engine
from umaocr.translation import LlamaAdapter
from umaocr.ui import ControlPanel


class SampleWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint
        )
        self.setGeometry(30, 50, 640, 300)
        self.lines = [
            "トレーニングを開始します",
            "スピードが10上がった",
            "スキルを獲得する",
        ]

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("white"))
        font = QFont("Yu Gothic")
        font.setPixelSize(30)
        painter.setFont(font)
        painter.setPen(QColor("black"))
        for index, text in enumerate(self.lines):
            painter.drawText(20, 65 + index * 80, text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rendered-frame",
        action="store_true",
        help="Use widget RGB render; does NOT validate DXcam",
    )
    args = parser.parse_args()
    kernel32 = ctypes.WinDLL("kernel32")
    # Keep this visible integration test on an active display; no power-plan changes.
    kernel32.SetThreadExecutionState(0x80000003)
    logging.basicConfig(level=logging.INFO)
    app = QApplication([])
    report = {
        "provenance": "controlled Japanese Qt window, not Steam game",
        "checks": {},
        "timings": [],
    }
    calls = []
    report["capture_backend"] = (
        "Qt widget render; DXcam not validated" if args.rendered_frame else "DXcam"
    )

    class CountingTranslator(LlamaAdapter):
        def translate(self, text, *, context=None):
            calls.append(text)
            return super().translate(text, context=context)

    with tempfile.TemporaryDirectory(prefix="umaocr-mvp-") as folder:
        project = Path(folder)
        (project / "config").mkdir()
        shutil.copyfile(
            ROOT / "config/menu_ja_zh.json", project / "config/menu_ja_zh.json"
        )
        config = load_settings()
        config["window_binding"]["enabled"] = False
        config["ui"]["display_mode"] = "fixed"
        config["ui"]["locked"] = False
        report["ocr_backend"] = "onnxruntime"
        config["region"] = None
        bus = EventBus()
        rendered_frame = [None]

        class RenderCapture:
            def __init__(self, region):
                pass

            def grab(self):
                return rendered_frame[0]

            def close(self):
                pass

        engine = Engine(
            config,
            bus.event.emit,
            root=project,
            translator_factory=CountingTranslator,
            capture_factory=RenderCapture if args.rendered_frame else None,
        )
        bus.event.connect(
            lambda event: (
                report["timings"].append(event) if event["type"] == "timing" else None
            )
        )
        panel = ControlPanel(config, engine, bus)
        panel.move(700, 50)
        source = SampleWindow()
        source.show()

        def pump(seconds=0.05):
            deadline = time.monotonic() + seconds
            while time.monotonic() < deadline:
                app.processEvents()
                if args.rendered_frame:
                    import numpy as np

                    image = (
                        source.grab()
                        .toImage()
                        .convertToFormat(QImage.Format.Format_RGB888)
                    )
                    data = np.frombuffer(image.constBits(), dtype=np.uint8).reshape(
                        image.height(), image.bytesPerLine()
                    )
                    rendered_frame[0] = (
                        data[:, : image.width() * 3]
                        .reshape(image.height(), image.width(), 3)
                        .copy()
                    )
                time.sleep(0.01)

        def wait_for(predicate, timeout=30):
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                if predicate():
                    pump()
                    return
                pump()
            raise AssertionError(
                f"MVP timeout. Status: {panel.status_label.text()}; rows: {panel.rows}"
            )

        def check(name, action):
            action()
            report["checks"][name] = "passed"
            print(f"{name}: passed", flush=True)

        try:
            engine.start_workers()
            engine.request_model("load")
            check(
                "panel_responsive_during_initialization",
                lambda: panel.opacity.setValue(81),
            )
            pump(0.2)
            wait_for(lambda: engine.online and engine.ocr_ready, timeout=180)
            assert "识别" not in panel.settings_dialog.pages
            panel.select_region()
            pump()
            selector = panel.selector
            start = source.geometry().topLeft() + QPoint(5, 5)
            end = source.geometry().bottomRight() - QPoint(5, 5)
            QTest.mousePress(selector, Qt.MouseButton.LeftButton, pos=start)
            QTest.mouseMove(selector, end)
            QTest.mouseRelease(selector, Qt.MouseButton.LeftButton, pos=end)
            selector.confirm_button.click()
            wait_for(lambda: engine.region is not None and not panel.selecting)
            report["checks"]["mouse_drag_region_selection"] = "passed"
            panel.toggle_running()
            wait_for(
                lambda: (
                    len(panel.rows) == 3
                    and all(row["translated"] for row in panel.rows)
                ),
                timeout=60,
            )
            assert [row["text"] for row in panel.rows] == source.lines
            assert len(calls) == 3, calls
            report["first_rows"] = panel.rows
            report["checks"]["three_lines_real_ocr_and_translation"] = "passed"
            assert panel.subtitle.isVisible()
            assert panel.subtitle.excluded and panel.excluded
            report["checks"]["application_exclusion_api_success"] = "passed"
            initial_calls = len(calls)
            source.lines = ["戻る", "ホーム", "キャンセル"]
            source.update()
            wait_for(
                lambda: (
                    len(panel.rows) == 3
                    and [row["translated"] for row in panel.rows]
                    == ["返回", "主页", "取消"]
                )
            )
            assert len(calls) == initial_calls
            report["checks"]["automatic_change_and_dictionary_immediate_display"] = (
                "passed"
            )
            source.lines = [
                "トレーニングを開始します",
                "スピードが10上がった",
                "スキルを獲得する",
            ]
            source.update()
            wait_for(
                lambda: (
                    len(panel.rows) == 3
                    and panel.rows[0]["text"] == source.lines[0]
                    and all(row["translated"] for row in panel.rows)
                )
            )
            assert len(calls) == initial_calls
            report["checks"]["repeat_page_reuses_cache"] = "passed"
            panel.table.selectRow(0)
            panel.correction.setText("开始训练（人工修正）")
            panel.save_correction()
            wait_for(lambda: panel.rows[0]["translated"] == "开始训练（人工修正）")
            report["checks"]["manual_correction_ui"] = "passed"
            panel.refresh()
            wait_for(
                lambda: (
                    len(panel.rows) == 3
                    and panel.rows[0]["translated"] == "开始训练（人工修正）"
                )
            )
            assert len(calls) == initial_calls
            report["checks"]["manual_refresh_keeps_cache"] = "passed"
            source.lines = ["ホーム"]
            source.update()
            wait_for(
                lambda: len(panel.rows) == 1 and panel.rows[0]["translated"] == "主页"
            )
            panel.translation_mode.setCurrentIndex(
                panel.translation_mode.findData("general")
            )
            wait_for(
                lambda: len(panel.rows) == 1 and panel.rows[0]["translated"] == "主页"
            )
            assert engine.policy.mode == "general"
            assert (
                json.loads(
                    (project / "data/user-settings.json").read_text(encoding="utf-8")
                )["translation_mode"]
                == "general"
            )
            panel.translation_mode.setCurrentIndex(
                panel.translation_mode.findData("umamusume")
            )
            source.lines = ["スペシャルウィーク"]
            source.update()
            wait_for(
                lambda: len(panel.rows) == 1 and panel.rows[0]["translated"] == "特别周"
            )
            assert len(calls) == initial_calls
            report["checks"][
                "translation_mode_saved_and_exact_character_without_model"
            ] = "passed"
            overrides = project / "data/term-overrides.json"
            overrides.write_text(
                json.dumps(
                    {"entries": [{"ja": "スペシャルウィーク", "zh": "测试角色译名"}]}
                ),
                encoding="utf-8",
            )
            panel.reload_terms()
            wait_for(
                lambda: (
                    len(panel.rows) == 1
                    and panel.rows[0]["translated"] == "测试角色译名"
                )
            )
            previous_policy = engine.policy
            overrides.write_text("invalid json", encoding="utf-8")
            panel.reload_terms()
            pump()
            assert engine.policy is previous_policy
            assert "重载失败" in panel.warning_label.text()
            overrides.unlink()
            panel.reload_terms()
            wait_for(
                lambda: len(panel.rows) == 1 and panel.rows[0]["translated"] == "特别周"
            )
            assert "重载失败" not in panel.warning_label.text()
            assert len(calls) == initial_calls
            report["checks"][
                "personal_term_reload_and_invalid_edit_preserves_policy"
            ] = "passed"
            panel.toggle_lock()
            user32 = ctypes.WinDLL("user32")
            user32.GetWindowLongPtrW.argtypes = [ctypes.c_void_p, ctypes.c_int]
            user32.GetWindowLongPtrW.restype = ctypes.c_ssize_t
            style = user32.GetWindowLongPtrW(int(panel.subtitle.winId()), -20)
            assert style & 0x20 and style & 0x8
            report["checks"]["locked_overlay_transparent_and_topmost"] = "passed"
            panel.toggle_hidden()
            assert not panel.subtitle.isVisible()
            panel.toggle_hidden()
            assert panel.subtitle.isVisible()
            report["checks"]["hide_show_preserves_processing"] = "passed"
            if 102 in panel.hotkeys.actions:
                kernel32 = ctypes.WinDLL("kernel32")
                user32.PostThreadMessageW(kernel32.GetCurrentThreadId(), 0x0312, 102, 0)
                wait_for(lambda: panel.hidden)
                panel.toggle_hidden()
                report["checks"]["native_hotkey_message_dispatch"] = "passed"
            else:
                report["checks"]["native_hotkey_message_dispatch"] = (
                    "registration conflict, panel fallback available"
                )
            source.lines = []
            source.update()
            wait_for(lambda: not panel.rows)
            assert not panel.subtitle.isVisible()
            report["checks"]["empty_region_removes_subtitles"] = "passed"
            assert panel.correction.text() == ""
            report["checks"]["page_change_clears_old_correction_editor"] = "passed"
            for page in (["以前の文章"], ["戻る"], ["キャンセル"]):
                source.lines = page
                source.update()
                pump(0.08)
            wait_for(
                lambda: len(panel.rows) == 1 and panel.rows[0]["translated"] == "取消"
            )
            report["checks"]["rapid_page_changes_latest_content"] = "passed"
            panel.toggle_running()
            assert not engine.running
            assert not engine.rows
            panel.toggle_running()
            wait_for(
                lambda: len(panel.rows) == 1 and panel.rows[0]["translated"] == "取消"
            )
            report["checks"]["pause_resume"] = "passed"
            panel.subtitle.excluded = False
            panel.subtitle.move(source.pos())
            assert panel.safe_overlay()
            assert not panel.region_rect().intersects(panel.subtitle.geometry())
            panel.subtitle.excluded = True
            report["checks"][
                "simulated_capture_exclusion_failure_moves_subtitle_outside_roi"
            ] = "passed"
            panel.grab().save(str(ROOT / "reports/mvp-control-panel.png"))
            panel.subtitle.grab().save(str(ROOT / "reports/mvp-subtitle.png"))
            panel.display_changed()
            assert not engine.running and engine.region is None
            report["checks"]["simulated_display_change_invalidates_region"] = "passed"
            # Inject a deterministic bad candidate to check the actual warning/correction UI.
            engine.online = False
            text = "スペシャルウィークが来た"
            engine.accept_ocr(
                engine.session,
                [TextLine(text, 0.99, (0, 0, 300, 40))],
                time.monotonic(),
                1,
            )
            key = engine.rows[0]["key"]
            engine.complete_translation(
                key,
                text,
                result="特殊的一周来了",
                context=engine.policy.prepare(text),
                policy_generation=engine.policy_generation,
            )
            wait_for(
                lambda: len(panel.rows) == 1 and panel.rows[0]["source"] == "术语待核对"
            )
            assert "术语待核对" in panel.subtitle.label.text()
            assert engine.cache.lookup(text, key) is None
            panel.table.selectRow(0)
            panel.correction.setText("特别周来了")
            panel.save_correction()
            wait_for(lambda: panel.rows[0]["source"] == "人工修正")
            report["checks"][
                "injected_term_warning_and_offline_manual_correction_ui"
            ] = "passed"
            report["model_requests"] = calls
            report["passed"] = True
        except Exception:
            import traceback

            report["passed"] = False
            report["error"] = traceback.format_exc()
            raise
        finally:
            panel.close()
            wait_for(lambda: panel.shutdown_complete, timeout=25)
            report["shutdown"] = panel.shutdown_report
            source.close()
            pump()
            report["worker_threads_stopped"] = all(
                not thread.is_alive() for thread in engine.threads
            )
            kernel32.SetThreadExecutionState(0x80000000)
            report_name = (
                f"mvp-{report['ocr_backend']}-rendered-integration.json"
                if args.rendered_frame
                else f"mvp-{report['ocr_backend']}-integration.json"
            )
            (ROOT / "reports" / report_name).write_text(
                json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
