import json
import os
import shutil
import time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest
from PySide6.QtCore import QRect, Qt
from PySide6.QtWidgets import QApplication

from umaocr import overlay, ui
from umaocr.app import EventBus
from umaocr.core import ROOT, Region, TextLine, load_settings
from umaocr.engine import Engine

_APP = None


def test_performance_summary_export_clear_and_offscreen_layout(panel, tmp_path, monkeypatch):
    collector = panel.engine.performance
    collector.sample("term_match_ms", .125)
    collector.sample("request_ms", 100)
    identity = collector.begin(detected=collector.clock() - 1)
    collector.mark(identity, "result")
    collector.ui_applied([identity])
    panel.refresh_performance()
    assert "P50/P95" in panel.performance_label.text()
    assert "0.1/0.1" in panel.performance_label.text()
    assert "不等于屏幕实际呈现" in panel.performance_label.text()
    report = tmp_path / "performance.json"
    monkeypatch.setattr(ui.QFileDialog, "getSaveFileName", lambda *a, **k: (str(report), "JSON"))
    panel.performance_export.click()
    assert json.loads(report.read_text(encoding="utf-8"))["completed"] == 1
    panel.settings_dialog.tabs.setCurrentIndex(2)
    from PySide6.QtGui import QFont, QFontDatabase

    # Offscreen Qt may not discover Windows system fonts automatically.
    font_path = Path("C:/Windows/Fonts/msyh.ttc")
    if font_path.is_file():
        font_id = QFontDatabase.addApplicationFont(str(font_path))
        families = QFontDatabase.applicationFontFamilies(font_id)
        if families:
            panel.settings_dialog.setFont(QFont(families[0], 9))
    panel.settings_dialog.show()
    QApplication.processEvents()
    assert panel.performance_label.width() > 0 and panel.performance_export.isVisible()
    assert panel.settings_dialog.grab().save(str(tmp_path / "performance-diagnostics.png"))
    panel.performance_clear.click()
    assert collector.snapshot()["completed"] == 0
    assert "无样本" in panel.performance_label.text()


def test_api_mode_updates_primary_controls_and_retains_local_selection(panel):
    from umaocr.api_translation import DEFAULT_API

    model = panel.config["translation"]["model"]
    panel.engine._commit_backend(("api", DEFAULT_API, None, True, False))
    assert panel.model_load.text() == "连接 API"
    assert panel.model_unload.text() == "断开 API"
    assert "hy-mt2-lite" in panel.model_choice.currentText()
    assert not panel.model_choice.isEnabled() and not panel.translation_device.isEnabled()
    assert panel.model_management.api_enabled.isChecked()
    assert not panel.model_import.isEnabled()
    panel.engine._commit_backend(("local", DEFAULT_API, None, False, False))
    assert panel.model_choice.currentData() == model
    assert panel.model_choice.isEnabled() and panel.translation_device.isEnabled()
    assert panel.model_load.text() == "加载"


def test_api_notice_decline_does_not_change_backend(panel, monkeypatch):
    monkeypatch.setattr(ui.QMessageBox, "question", lambda *a: ui.QMessageBox.StandardButton.No)
    monkeypatch.setattr(panel.engine, "request_backend", lambda *a, **k: pytest.fail("enabled"))
    panel.model_management.api_enabled.setChecked(True)
    assert not panel.model_management.api_enabled.isChecked()
    assert panel.config["translation"].get("backend", "local") == "local"


def test_api_dialog_opens_without_network_and_masks_key(panel, monkeypatch):
    from PySide6.QtWidgets import QLineEdit

    from umaocr import api_ui

    monkeypatch.setattr(api_ui, "read_key", lambda root: "test-key")
    monkeypatch.setattr(api_ui, "ApiAdapter", lambda *a, **k: pytest.fail("network on open"))
    dialog = api_ui.ApiConfigDialog(panel)
    assert dialog.key.echoMode() == QLineEdit.EchoMode.Password
    assert dialog.values()[0]["model"] == "hy-mt2-lite"
    dialog.reject()


def test_api_advanced_starts_collapsed_with_requested_defaults(panel, monkeypatch):
    from umaocr import api_ui

    monkeypatch.setattr(api_ui, "read_key", lambda root: "test-key")
    dialog = api_ui.ApiConfigDialog(panel)
    assert not dialog.advanced_toggle.isChecked()
    assert dialog.advanced_panel.isHidden()
    assert dialog.concurrency.value() == 4 and dialog.request_interval.value() == 0
    assert dialog.batch_enabled.isChecked()
    dialog.advanced_toggle.setChecked(True)
    assert not dialog.advanced_panel.isHidden()
    dialog.concurrency.setValue(2)
    dialog.request_interval.setValue(.75)
    dialog.advanced_toggle.setChecked(False)
    assert dialog.advanced_panel.isHidden()
    assert dialog.advanced_values() == {"concurrency": 2, "request_interval_seconds": .75, "batch_enabled": True}
    dialog.reject()


def test_api_advanced_save_is_forwarded_and_cancel_keeps_settings(panel, monkeypatch):
    from umaocr import api_ui

    monkeypatch.setattr(api_ui, "read_key", lambda root: "test-key")
    requests = []
    monkeypatch.setattr(panel.engine, "request_backend", lambda *a, **kwargs: requests.append(kwargs))

    def finish(dialog):
        dialog.batch_enabled.setChecked(False)
        dialog.concurrency.setValue(3)
        dialog.request_interval.setValue(2.5)
        return ui.QDialog.DialogCode.Accepted

    monkeypatch.setattr(api_ui.ApiConfigDialog, "exec", finish)
    panel.configure_api()
    assert requests[0]["advanced"] == {"concurrency": 3, "request_interval_seconds": 2.5, "batch_enabled": False}
    requests.clear()
    monkeypatch.setattr(api_ui.ApiConfigDialog, "exec", lambda dialog: ui.QDialog.DialogCode.Rejected)
    panel.configure_api()
    assert not requests
    assert panel.config["translation"]["api_advanced"] == {"concurrency": 4, "request_interval_seconds": 0, "batch_enabled": True}


def test_batch_toggle_keeps_display_and_unsaved_correction_without_http(panel, monkeypatch):
    from umaocr import api_translation
    from umaocr.api_limits import validate_advanced

    monkeypatch.setattr(api_translation, "read_key", lambda root: "mock")
    panel.engine._commit_backend(("api", api_translation.DEFAULT_API, None, True, False))
    panel.engine.online = True
    panel.engine.model_state = "loaded"
    panel.table.selectRow(0)
    panel.correction.setText("尚未保存的人工编辑")
    old_translation = panel.engine.rows[0]["translated"]
    panel.engine.request_backend("api", api_translation.DEFAULT_API, key="mock",
                                 advanced=validate_advanced({"batch_enabled": False}))
    assert panel.correction.text() == "尚未保存的人工编辑"
    assert panel.engine.rows[0]["translated"] == old_translation
    assert panel.engine.online and panel.engine.model_state == "loaded"
    assert panel.engine.model_commands.empty()
    assert not panel.engine.metrics["api_http_requests"]
    assert not load_settings(panel.engine.root)["translation"]["api_advanced"]["batch_enabled"]


def test_explicit_api_test_is_background_and_does_not_persist(panel, monkeypatch):
    import threading

    from umaocr import api_ui

    started, release = threading.Event(), threading.Event()
    calls = []

    class Adapter:
        def __init__(self, *a, **k):
            pass

        def connect(self):
            calls.append("connect")

        def translate(self, text):
            calls.append(text)
            started.set()
            assert release.wait(2)

        def close(self):
            pass

        def cancel_startup(self):
            release.set()

    monkeypatch.setattr(api_ui, "read_key", lambda root: "test-key")
    monkeypatch.setattr(api_ui, "ApiAdapter", Adapter)
    before = dict(panel.config["translation"])
    dialog = api_ui.ApiConfigDialog(panel)
    dialog.test_connection()
    assert started.wait(1)
    assert not dialog.test.isEnabled() and not dialog.save.isEnabled()
    assert panel.config["translation"] == before
    release.set()
    dialog.worker.join(2)
    QApplication.processEvents()
    assert dialog.test.isEnabled() and "成功" in dialog.message.text()
    assert calls == ["connect", "こんにちは"]
    dialog.reject()


def test_api_mode_load_bypasses_local_missing_file_prompt(panel, monkeypatch):
    from umaocr.api_translation import DEFAULT_API

    panel.engine._commit_backend(("api", DEFAULT_API, None, True, False))
    calls = []
    monkeypatch.setattr(panel.engine, "request_model", calls.append)
    monkeypatch.setattr(panel, "show_translation_settings", lambda: pytest.fail("GGUF prompt"))
    panel.load_model()
    assert calls == ["load"]


def test_api_cooldown_is_visible_and_stale_service_events_are_ignored(panel):
    from umaocr.api_translation import DEFAULT_API, api_identity

    panel.engine._commit_backend(("api", DEFAULT_API, None, True, False))
    panel.engine.model_state = "loaded"
    scope = api_identity(panel.config["translation"])
    panel.receive({"type": "api_wait", "scope": scope, "seconds": 30, "text": "API 请求频率受限；冷却 30 秒"})
    assert "冷却 30 秒" in panel.model_status.text()
    assert panel.model_management.api_status.text() == "冷却 30 秒"
    assert "请求频率受限" in panel.model_management.progress.text()
    panel.receive({"type": "api_wait", "scope": "old-service", "seconds": 99, "text": "过期事件"})
    assert "过期事件" not in panel.model_status.text()
    panel.receive({"type": "api_wait", "scope": scope, "seconds": 0, "text": ""})
    assert not panel.model_management.progress.text()
    assert "已连接" in panel.model_status.text()


def test_missing_builtin_opens_translation_settings_without_loading(panel, monkeypatch):
    calls = []
    monkeypatch.setattr(panel.engine, "model_available", lambda model=None: False)
    monkeypatch.setattr(panel.engine, "request_model", calls.append)
    assert panel.model_label("hy-mt2:1.8b-q8_0") == "Hy-MT2 精细 · 1.8B Q8_0（文件缺失）"
    panel.load_model()
    assert not calls and panel.settings_dialog.isVisible()
    assert panel.settings_dialog.tabs.currentIndex() == 0
    assert panel.model_unload.text() == "释放模型"


def test_model_refresh_reads_registry_once_and_reuses_widgets(panel, monkeypatch):
    from umaocr import model_management_ui
    from umaocr.model_config import DEFAULT_MODEL

    reads = []
    monkeypatch.setattr(model_management_ui, "read_registry", lambda root: reads.append(root) or {})
    management = panel.model_management
    first = management.controls[DEFAULT_MODEL]["download"]
    management.refresh("loading")
    assert len(reads) == 1
    assert management.controls[DEFAULT_MODEL]["download"] is first
    assert not first.isEnabled()


def test_model_rows_default_source_and_busy_controls(panel):
    from umaocr.model_config import DEFAULT_MODEL

    panel.engine.model_sources["custom"] = "D:/external.gguf"
    panel.model_management.refresh()
    assert list(panel.model_management.controls) == [DEFAULT_MODEL, "custom"]
    assert not hasattr(panel.model_management, "source")
    assert set(panel.model_management.controls[DEFAULT_MODEL]) == {"description", "path", "detect", "download"}
    assert "预设：" not in panel.model_management.controls[DEFAULT_MODEL]["description"].text()
    assert "默认预设" not in panel.model_management.controls["custom"]["description"].text()
    panel.receive({"type": "model_state", "model": DEFAULT_MODEL, "state": "downloading", "error": ""})
    assert panel.model_cancel_import.isEnabled() and panel.model_cancel_import.text() == "取消下载"
    assert not panel.model_management.controls[DEFAULT_MODEL]["download"].isEnabled()
    assert not panel.model_management.controls[DEFAULT_MODEL]["detect"].isEnabled()


def test_download_dialog_selects_source_and_uses_fixed_directory(panel, monkeypatch):
    from umaocr.model_import import BUILTIN_PATH

    requests = []

    def accept(dialog):
        assert dialog.source.currentData() == "modelscope"
        dialog.source.setCurrentIndex(dialog.source.findData("hf-mirror"))
        return ui.QDialog.DialogCode.Accepted

    monkeypatch.setattr(ui.ModelDownloadDialog, "exec", accept)
    monkeypatch.setattr(ui.QFileDialog, "getExistingDirectory", lambda *a: pytest.fail("path selection"))
    monkeypatch.setattr(panel.engine, "request_model_import", lambda path, **kwargs: requests.append((path, kwargs)))
    panel.download_builtin_model()
    assert requests == [(panel.engine.root / os.path.dirname(BUILTIN_PATH), {"builtin": True, "download_source": "hf-mirror", "builtin_model": "hy-mt2:1.8b-q8_0"})]
    assert panel.config["translation"]["download_source"] == "hf-mirror"


def test_cancel_download_dialog_does_not_start_or_change_source(panel, monkeypatch):
    monkeypatch.setattr(ui.ModelDownloadDialog, "exec", lambda dialog: ui.QDialog.DialogCode.Rejected)
    monkeypatch.setattr(panel.engine, "request_model_import", lambda *a, **k: pytest.fail("download started"))
    before = panel.config["translation"].get("download_source", "modelscope")
    panel.download_builtin_model()
    assert panel.config["translation"].get("download_source", "modelscope") == before


def test_removing_status_clears_and_import_row_stays_above_models(panel):
    from umaocr.model_config import DEFAULT_MODEL

    panel.engine.model_sources["custom"] = "D:/external.gguf"
    page = panel.model_management.local_layout
    panel.receive({"type": "model_state", "model": DEFAULT_MODEL, "state": "removing", "error": ""})
    assert "正在移除" in panel.model_management.progress.text()
    assert page.itemAt(page.indexOf(panel.model_management.builtin_toggle) - 1).layout().itemAt(0).widget() is panel.model_import
    panel.engine.model_sources.pop("custom")
    panel.receive({"type": "model_state", "model": DEFAULT_MODEL, "state": "unloaded", "error": "", "models": [DEFAULT_MODEL]})
    assert "custom" not in panel.model_management.controls
    assert not panel.model_management.progress.text() and panel.model_management.progress.isHidden()
    assert page.itemAt(page.indexOf(panel.model_management.builtin_toggle) - 1).layout().itemAt(0).widget() is panel.model_import


def test_detect_button_requests_background_project_detection(panel, monkeypatch):
    requested = []
    monkeypatch.setattr(panel.engine, "request_model_import", lambda path, **kwargs: requested.append((path, kwargs)))
    panel.detect_builtin_model()
    assert requested == [(panel.engine.root, {"builtin": True, "detect": True, "builtin_model": "hy-mt2:1.8b-q8_0"})]


def test_reset_dialog_defaults_and_cancel_preserves_settings(panel):
    from umaocr.model_management_ui import ResetDialog

    dialog = ResetDialog(panel)
    assert dialog.settings_only.isChecked() and not dialog.all_data.isChecked()
    assert dialog.confirm.text() == "重置并退出"
    dialog.all_data.setChecked(True)
    assert "人工修正和历史无法撤销" in dialog.details.text()
    dialog.reject()
    assert panel.reset_scope is None and not panel.closing


@pytest.mark.parametrize("all_data", [False, True])
def test_reset_shutdown_does_not_recreate_settings_or_delete_weights(panel, all_data):
    root = panel.engine.root
    panel.persist()
    weight = root / "data/keep.gguf"
    weight.write_bytes(b"GGUFfixture")
    registry = root / "data/models.json"
    registry.write_text('{"version":1,"models":{}}', encoding="utf-8")
    panel.reset_scope = all_data
    panel.close()
    deadline = time.monotonic() + 5
    while not panel.shutdown_complete and time.monotonic() < deadline:
        QApplication.processEvents()
        time.sleep(0.01)
    assert panel.shutdown_complete and panel.shutdown_report.get("reset_complete")
    assert not (root / "data/user-settings.json").exists()
    assert (root / "data/translations.sqlite3").exists() != all_data
    assert registry.exists() != all_data and weight.exists()
    panel.persist()
    assert not (root / "data/user-settings.json").exists()


def test_reset_aborts_if_worker_cleanup_fails(panel, monkeypatch):
    from umaocr import reset

    calls = []
    monkeypatch.setattr(panel.engine, "shutdown", lambda **kwargs: {"errors": ["worker busy"], "worker_threads_stopped": False})
    monkeypatch.setattr(reset, "reset_user_data", lambda *a, **k: calls.append(True))
    monkeypatch.setattr(ui.QMessageBox, "critical", lambda *a: None)
    panel.persist()
    panel.reset_scope = True
    panel.close()
    deadline = time.monotonic() + 5
    while not panel.shutdown_complete and time.monotonic() < deadline:
        QApplication.processEvents()
        time.sleep(0.01)
    assert not calls and not panel.shutdown_report.get("reset_complete")
    assert (panel.engine.root / "data/user-settings.json").exists()
    panel.engine.cache.close()


def test_model_import_controls_dialog_and_success_selection(panel, monkeypatch):
    requested = []
    monkeypatch.setattr(ui.QFileDialog, "getOpenFileName", lambda *args: ("D:/中文 模型/weights.gguf", ""))
    monkeypatch.setattr(panel.engine, "request_model_import", requested.append)
    panel.import_local_model()
    assert requested == ["D:/中文 模型/weights.gguf"]
    model = panel.config["translation"]["model"]
    panel.receive({"type": "model_state", "model": model, "state": "importing", "error": ""})
    assert not panel.model_import.isEnabled() and not panel.model_load.isEnabled()
    assert panel.model_cancel_import.isEnabled() and not panel.model_choice.isEnabled()
    imported = "gguf:fixture"
    panel.receive({"type": "model_state", "model": imported, "state": "unloaded", "error": ""})
    assert panel.model_choice.currentData() == imported
    assert panel.model_import.isEnabled() and not panel.model_cancel_import.isEnabled()


def test_translation_device_persists_and_locks_during_load(panel):
    panel.translation_device.setCurrentIndex(panel.translation_device.findData("CPU"))
    assert panel.config["translation"]["device"] == "CPU"
    saved = json.loads((panel.engine.root / "data/user-settings.json").read_text(encoding="utf-8"))
    assert saved["translation_device"] == "CPU"
    model = panel.config["translation"]["model"]
    panel.receive({"type": "model_state", "model": model, "state": "loading", "error": ""})
    assert not panel.translation_device.isEnabled()
    panel.receive({"type": "model_state", "model": model, "state": "unloaded", "error": ""})
    assert panel.translation_device.isEnabled()


def test_dropdown_delete_keeps_current_selection_and_protects_builtin(panel, monkeypatch):
    from PySide6.QtTest import QTest

    model = "umaocr-local-old:latest"
    panel.engine.model_sources[model] = "D:/中文 模型/weights.gguf"
    current = panel.model_choice.currentData()
    panel.receive({"type": "model_state", "model": current, "state": "unloaded", "error": "", "models": [model]})
    row = panel.model_choice.findData(model)
    assert "旧记录" in panel.model_choice.itemText(row)
    assert not panel.model_choice.can_remove(current)
    from umaocr.builtin_models import BUILTINS

    assert all(not panel.model_choice.can_remove(name) for name in BUILTINS)
    assert panel.model_choice.can_remove(model)
    requested, selected = [], []
    monkeypatch.setattr(panel.engine, "request_model_remove", requested.append)
    monkeypatch.setattr(panel.engine, "select_model", selected.append)
    panel.model_choice.showPopup()
    QApplication.processEvents()
    index = panel.model_choice.model().index(row, 0)
    button = panel.model_choice.button_rect(panel.model_choice.view().visualRect(index))
    QTest.mouseClick(panel.model_choice.view().viewport(), Qt.MouseButton.LeftButton, pos=button.center())
    QApplication.processEvents()
    assert requested == [model] and not selected
    assert panel.model_choice.currentData() == current
    assert not hasattr(panel, "model_remove")
    panel.receive({"type": "model_state", "model": current, "state": "removing", "error": ""})
    assert not panel.model_load.isEnabled() and not panel.model_choice.isEnabled()


@pytest.fixture
def panel(tmp_path, monkeypatch):
    global _APP
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    _APP = QApplication.instance() or QApplication([])
    from umaocr.model_management_ui import ModelManagement

    monkeypatch.setattr(ModelManagement, "scan_gpus", lambda self: None)
    monkeypatch.setattr(ui, "exclude_capture", lambda widget: True)
    monkeypatch.setattr(overlay, "exclude_capture", lambda widget: True)
    monkeypatch.setattr(ui, "native_screen_name", lambda screen: "one")
    monkeypatch.setattr(overlay, "qt_region", lambda region: (20, 30, 400, 200))
    monkeypatch.setattr(
        ui, "Hotkeys", lambda *args: SimpleNamespace(close=lambda: None)
    )
    (tmp_path / "config").mkdir()
    shutil.copy(ROOT / "config/development.yaml", tmp_path / "config")
    (tmp_path / "config/menu_ja_zh.json").write_text('{"entries":{}}', encoding="utf-8")
    config = load_settings(tmp_path)
    config["region"] = None
    config["window_binding"]["enabled"] = False
    config["ui"].update(display_mode="original", font_px=20)
    bus = EventBus()
    engine = Engine(config, bus.event.emit, root=tmp_path)
    instance = ui.ControlPanel(config, engine, bus)
    instance.guard.stop()
    monkeypatch.setattr(instance.probe, "ensure", lambda *args: (True, "passed"))
    monkeypatch.setattr(instance, "safe_overlay", lambda **kwargs: True)
    engine.set_region(Region("one", (0, 0, 800, 600), (20, 20, 620, 320)))
    engine.accept_ocr(
        engine.session, [TextLine("本文です", 1, (20, 20, 500, 140))], 0, 1
    )
    engine.correct(engine.rows[0]["text"], "这是正文，速度提高10。")
    instance.correction.clearFocus()
    instance.table.clearFocus()
    instance.render_subtitle()
    yield instance
    instance.dictionary_dialog.dispose()
    instance.correction_dialog.dispose()
    instance.dictionary_dialog.stop_workers()
    instance.correction_dialog.stop_workers()
    instance.shutdown_complete = True
    instance.original.close()
    instance.probe.close()
    instance.subtitle.close()
    if instance.comparison_dialog:
        instance.comparison_dialog.close()
    instance.close()
    engine.shutdown()
    _APP.processEvents()


def complete_retranslation(panel, translated="模型新候选"):
    panel.engine.online = True
    assert not panel.engine.retranslation_reason(panel.engine.rows[0])
    panel.table.selectRow(0)
    panel.retranslate_selected()
    _, (key, pending) = panel.engine.manual_jobs.popitem()
    panel.engine._complete_retranslation(key, pending, result=translated)
    return pending


def test_single_retranslation_buttons_candidate_and_nonmodal_comparison(panel):
    panel.table.selectRow(0)
    panel.update_retranslation_controls()
    assert not panel.retranslate_button.isEnabled()
    assert "加载" in panel.retranslate_button.toolTip()
    old = panel.rows[0]["translated"]
    pending = complete_retranslation(panel)
    assert panel.rows[0]["translated"] == old  # The fixture has an authoritative correction.
    assert panel.comparison_dialog is None  # Completion never opens a window.
    panel.open_comparison()
    dialog = panel.comparison_dialog
    assert not dialog.isModal() and dialog.excluded
    assert dialog.source.toPlainText() == pending.text
    assert dialog.previous.toPlainText() == old
    assert dialog.candidate.toPlainText() == "模型新候选"
    assert dialog.fill.isEnabled()
    dialog.fill.click()
    assert panel.correction.text() == "模型新候选"
    assert panel.engine.cache.correction(pending.text)["translated"] == old
    panel.save_correction()
    assert panel.engine.cache.correction(pending.text)["translated"] == "模型新候选"


def test_retranslation_does_not_overwrite_editor_and_fill_confirms_dirty_text(panel, monkeypatch):
    panel.engine.online = True
    panel.table.selectRow(0)
    panel.correction.setText("正在输入的修正")
    panel.retranslate_selected()
    assert not panel.retranslate_button.isEnabled()
    _, (key, pending) = panel.engine.manual_jobs.popitem()
    panel.engine._complete_retranslation(key, pending, result="候选结果")
    assert panel.correction.text() == "正在输入的修正"
    panel.open_comparison()
    dialog = panel.comparison_dialog
    monkeypatch.setattr(ui.QMessageBox, "question", lambda *a: ui.QMessageBox.StandardButton.No)
    dialog.fill.click()
    assert panel.correction.text() == "正在输入的修正"
    monkeypatch.setattr(ui.QMessageBox, "question", lambda *a: ui.QMessageBox.StandardButton.Yes)
    dialog.fill.click()
    assert panel.correction.text() == "候选结果"


def test_comparison_is_bound_to_sentence_and_invalidated_on_page_change(panel):
    complete_retranslation(panel)
    panel.open_comparison()
    dialog = panel.comparison_dialog
    source = dialog.source.toPlainText()
    panel.engine.accept_ocr(panel.engine.session, [
        TextLine("本文です", 1, (20, 20, 500, 140)),
        TextLine("別の文章", 1, (20, 180, 500, 220)),
    ], time.monotonic(), 1)
    panel.table.selectRow(1)
    panel.update_retranslation_controls()
    assert dialog.source.toPlainText() == source
    dialog.fill.click()
    assert panel.table.currentRow() == 0
    panel.engine.accept_ocr(panel.engine.session, [TextLine("次のページ", 1, (20, 20, 500, 140))],
                            time.monotonic(), 1, page_changed=True)
    assert not dialog.fill.isEnabled()
    assert "失效" in dialog.status.text()
    assert not panel.engine.retranslations


def test_closing_comparison_does_not_cancel_request_and_capture_guard_covers_it(panel):
    panel.engine.online = True
    panel.table.selectRow(0)
    panel.retranslate_selected()
    panel.open_comparison()
    dialog = panel.comparison_dialog
    dialog.excluded = False
    area = panel.region_rect()
    dialog.setGeometry(area)
    assert panel.settings_blocks_capture()
    dialog.close()
    assert panel.engine.manual_jobs
    assert not panel.settings_blocks_capture()


def test_page_change_during_fill_confirmation_does_not_replace_editor(panel, monkeypatch):
    complete_retranslation(panel)
    panel.open_comparison()
    panel.correction.setText("未保存编辑")
    def confirm(*args):
        panel.engine.refresh()
        return ui.QMessageBox.StandardButton.Yes
    monkeypatch.setattr(ui.QMessageBox, "question", confirm)
    panel.comparison_dialog.fill.click()
    assert panel.correction.text() == "未保存编辑"
    assert not panel.comparison_dialog.fill.isEnabled()


def test_comparison_refresh_keeps_user_text_selection_for_copy(panel):
    complete_retranslation(panel)
    panel.open_comparison()
    dialog = panel.comparison_dialog
    dialog.candidate.selectAll()
    dialog.previous.selectAll()
    selected = dialog.candidate.textCursor().selectedText()
    old_selected = dialog.previous.textCursor().selectedText()
    panel.update_retranslation_controls()
    assert dialog.candidate.textCursor().selectedText() == selected
    assert dialog.previous.textCursor().selectedText() == old_selected


def test_retranslate_button_blocks_only_duplicate_requests(panel):
    panel.engine.online = True
    panel.table.selectRow(0)
    panel.update_retranslation_controls()
    assert panel.retranslate_button.isEnabled()
    panel.retranslate_button.click()
    assert panel.engine.manual_jobs
    assert not panel.retranslate_button.isEnabled()  # Only the duplicate request is blocked.


def test_modes_switch_only_rendering_and_preserve_independent_opacities(panel):
    engine = panel.engine
    session, version, metrics = engine.session, engine.version, dict(engine.metrics)
    assert panel.original.isVisible() and not panel.subtitle.isVisible()
    assert panel.font_label.text() == "自动字号上限"
    assert not panel.lock_button.isEnabled()
    assert panel.original_style.currentData() == "native"
    assert panel.opacity_label.text() == "备用底板不透明度"
    for style in ("simple", "glass", "classic"):
        panel.original_style.setCurrentIndex(panel.original_style.findData(style))
        assert panel.original.style == panel.config["ui"]["original_style"] == style
        assert panel.opacity_label.text() == "背景不透明度"
    panel.opacity.setValue(65)
    assert panel.config["ui"]["original_opacity"] == 65
    fixed_opacity = panel.config["ui"]["opacity"]
    panel.display_mode.setCurrentIndex(panel.display_mode.findData("fixed"))
    assert not panel.original_style.isEnabled()
    assert panel.opacity.value() == fixed_opacity
    assert panel.subtitle.isVisible() and not panel.original.isVisible()
    assert panel.font_label.text() == "字号"
    assert panel.lock_button.isEnabled()
    panel.opacity.setValue(55)
    panel.display_mode.setCurrentIndex(panel.display_mode.findData("original"))
    assert panel.opacity.value() == 65 and panel.config["ui"]["opacity"] == 55
    assert (engine.session, engine.version) == (session, version)
    assert engine.metrics == metrics


def test_suspended_binding_and_revalidation_gate_hide_old_translations(panel):
    panel.config["window_binding"]["enabled"] = True
    panel.binding.current = SimpleNamespace(foreground=True, dpi=96)
    panel.engine.suspend_capture(True)
    panel.render_subtitle()
    assert not panel.original.isVisible() and not panel.subtitle.isVisible()
    panel.engine.suspend_capture(False)
    panel.render_subtitle()
    assert not panel.original.isVisible()
    panel.engine.accept_ocr(
        panel.engine.session,
        [TextLine("本文です", 1, (20, 20, 500, 140))],
        0,
        1,
        capture_version=panel.engine.capture_version,
    )
    assert panel.original.isVisible()


def test_f9_hides_both_modes_without_resetting_state(panel):
    session = panel.engine.session
    panel.toggle_hidden()
    assert not panel.original.isVisible() and not panel.subtitle.isVisible()
    panel.toggle_hidden()
    assert panel.original.isVisible() and panel.engine.session == session


def test_original_waiting_error_and_low_confidence_do_not_draw_placeholders(panel):
    panel.rows = [
        {
            "id": 3,
            "text_version": 1,
            "translated": "",
            "source": "失败",
            "box": (20, 20, 500, 140),
        }
    ]
    panel.render_subtitle()
    assert not panel.original.isVisible() and not panel.subtitle.isVisible()


def test_dense_placement_keeps_all_original_items_without_fixed_subtitles(panel):
    good = dict(panel.rows[0])
    bad = dict(
        good,
        id=99,
        translated="数字10和否定内容不能截断。" * 200,
        box=(20, 230, 100, 260),
    )
    panel.rows = [good, bad]
    panel.render_subtitle()
    assert panel.original.isVisible() and not panel.subtitle.isVisible()
    assert [item.item_id for item in panel.original.placed] == [good["id"], bad["id"]]
    assert not panel.subtitle.label.text()
    assert "暂未原位置显示" not in panel.status_label.text()


def test_original_exclusion_failure_never_switches_to_fixed(panel, monkeypatch):
    monkeypatch.setattr(panel.probe, "ensure", lambda *args: (False, "捕获排除未通过"))
    panel.render_subtitle()
    assert not panel.original.isVisible() and not panel.subtitle.isVisible()
    assert "捕获排除未通过" in panel.status_label.text()


def test_original_reveal_failure_never_switches_to_fixed(panel, monkeypatch):
    monkeypatch.setattr(panel.original, "reveal", lambda: False)
    panel.render_subtitle()
    assert not panel.original.isVisible() and not panel.subtitle.isVisible()
    assert "捕获排除失败" in panel.status_label.text()


def test_original_without_region_does_not_show_fixed_subtitles(panel):
    panel.engine.region = None
    panel.render_subtitle()
    assert not panel.original.isVisible() and not panel.subtitle.isVisible()


def test_ready_name_and_waiting_dialogue_explain_why_source_is_still_visible(panel):
    ready = dict(panel.rows[0])
    waiting = dict(ready, id=99, translated="", source="待翻译", phase="等待识别确认", box=(20, 230, 500, 280))
    panel.rows = [ready, waiting]
    panel.render_subtitle()
    assert panel.original.isVisible()
    assert "等待识别确认" in panel.status_label.text()
    assert not panel.subtitle.isVisible()
    waiting.update(translated="正文已经完成。", source="模型翻译", phase="最终译文")
    panel.render_subtitle()
    assert panel.status_label.text() == "原位置字幕已更新"


def test_fixed_subtitle_never_requests_focus_even_unlocked_or_restyled(panel):
    for locked in (False, True, False):
        panel.config["ui"]["locked"] = locked
        panel.subtitle.apply_style()
        assert panel.subtitle.windowFlags() & Qt.WindowType.WindowDoesNotAcceptFocus
        assert panel.subtitle.testAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        assert panel.subtitle.focusPolicy() == Qt.FocusPolicy.NoFocus


def test_layout_fallback_does_not_misreport_panel_capture_exclusion(panel, monkeypatch):
    panel.subtitle.hide()
    panel.excluded = True
    monkeypatch.setattr(panel, "region_rect", lambda: QRect(panel.geometry()))
    assert ui.ControlPanel.safe_overlay(panel, force_outside=True)
    assert not ui.ControlPanel.safe_overlay(
        panel, force_outside=True, unverified_exclusion=True
    )


def test_panel_table_and_correction_focus_keep_subtitles_visible(panel):
    panel.config["window_binding"]["enabled"] = True
    panel.binding.current = SimpleNamespace(foreground=True, dpi=96)
    for widget in (panel.table, panel.correction):
        widget.setFocus()
        _APP.processEvents()
        panel.render_subtitle()
        assert panel.original.isVisible()
        assert not panel.engine.suspended


def test_background_updates_results_but_hides_both_subtitle_modes(panel):
    panel.config["window_binding"]["enabled"] = True
    panel.binding.current = SimpleNamespace(foreground=False, dpi=96)
    for mode in ("original", "fixed"):
        panel.config["ui"]["display_mode"] = mode
        panel.render_subtitle()
        assert not panel.subtitle.isVisible() and not panel.original.isVisible()
        assert panel.rows[0]["translated"] and not panel.engine.suspended
    panel.config["ui"]["display_mode"] = "original"
    panel.binding.current.foreground = True
    panel.render_subtitle()
    assert panel.original.isVisible()


def test_settings_single_instance_tabs_persistence_and_no_model_load(panel):
    from PySide6.QtWidgets import QDialog

    dialog = panel.settings_dialog
    panel.open_settings()
    assert dialog.isVisible() and not dialog.isModal()
    assert [dialog.tabs.tabText(index) for index in range(dialog.tabs.count())] == ["翻译", "字幕", "诊断", "快捷键"]
    assert set(dialog.pages) == {"翻译", "字幕", "诊断", "快捷键"}
    assert dialog.isAncestorOf(panel.translation_mode)
    assert dialog.isAncestorOf(panel.opacity)
    assert dialog.isAncestorOf(panel.metrics_label)
    assert not dialog.isAncestorOf(panel.model_choice)
    panel.font_size.setValue(25)
    dialog.reject()
    assert not dialog.isVisible()
    panel.open_settings()
    assert panel.settings_dialog is dialog and panel.font_size.value() == 25
    assert len(panel.findChildren(QDialog, options=Qt.FindChildOption.FindDirectChildrenOnly)) == 3
    assert panel.dictionary_dialog is not panel.correction_dialog
    import json

    saved = json.loads((panel.engine.root / "data/user-settings.json").read_text(encoding="utf-8"))
    assert saved["ui"]["original_font_px"] == 25
    assert saved["ui"]["font_px"] == 20
    panel.display_mode.setCurrentIndex(panel.display_mode.findData("fixed"))
    assert panel.font_size.value() == 20
    panel.display_mode.setCurrentIndex(panel.display_mode.findData("original"))
    assert panel.font_size.value() == 25
    assert panel.engine.translator is None and panel.engine.model_commands.empty()


def finish_management(dialog):
    deadline = time.monotonic() + 3
    while dialog.busy and time.monotonic() < deadline:
        _APP.processEvents()
        time.sleep(0.005)
    _APP.processEvents()
    assert not dialog.busy


def test_dictionary_ui_search_save_disable_restore_and_validation(panel):
    dialog = panel.dictionary_dialog
    dialog.open()
    finish_management(dialog)
    assert dialog.isVisible() and not dialog.isModal() and dialog.excluded
    page = dialog.pages[0]
    page.search.setText("特别周")
    assert page.table.rowCount() == len(page.visible_rows) >= 1
    assert all("特别周" in row["zh"] for row in page.visible_rows)
    character_row = next(index for index, row in enumerate(page.visible_rows)
                         if row["ja"] == "スペシャルウィーク")
    page.table.selectRow(character_row)
    assert page.ja.text() == "スペシャルウィーク"
    page.zh.setText("小特")
    page.aliases.setText("スペ")
    page.save()
    finish_management(dialog)
    assert panel.engine.policy.exact("スペ") == "小特"
    page.origin.setCurrentText("个人覆盖")
    page.search.setText("スペ")
    assert page.table.rowCount() == 1
    page.table.selectRow(0)
    page.action("delete")
    finish_management(dialog)
    assert panel.engine.policy.exact("スペ") is None
    page.origin.setCurrentText("全部来源")
    page.enabled.setCurrentText("已禁用")
    assert page.table.rowCount() == 1
    page.table.selectRow(0)
    page.action("restore")
    finish_management(dialog)
    assert panel.engine.policy.exact("スペシャルウィーク") == "特别周"
    page.new()
    page.ja.setText("新語")
    page.save()
    finish_management(dialog)
    assert "zh" in dialog.message.text()
    page.reset_editor()
    dialog.tabs.setCurrentIndex(1)
    finish_management(dialog)
    page = dialog.pages[1]
    page.ja.setText("新メニュー")
    page.zh.setText("新菜单")
    page.save()
    finish_management(dialog)
    assert panel.engine.glossary["新メニュー"] == "新菜单"
    assert not panel.engine.service_used


def test_dictionary_dirty_close_cancel_then_discard(panel, monkeypatch):
    dialog = panel.dictionary_dialog
    dialog.open()
    finish_management(dialog)
    page = dialog.pages[0]
    page.ja.setText("未保存")
    monkeypatch.setattr(ui.QMessageBox, "question", lambda *args: ui.QMessageBox.StandardButton.Cancel)
    dialog.close()
    assert dialog.isVisible()
    monkeypatch.setattr(ui.QMessageBox, "question", lambda *args: ui.QMessageBox.StandardButton.Discard)
    dialog.close()
    assert not dialog.isVisible()
    assert not panel.engine.override_glossary.exists()


def test_correction_ui_history_restore_and_stale_revision(panel):
    engine, dialog = panel.engine, panel.correction_dialog
    text = engine.rows[0]["text"]
    engine.correct(text, "第二版")
    panel.table.selectRow(0)
    panel.open_corrections()
    finish_management(dialog)
    assert dialog.search.text() == text
    dialog.table.selectRow(0)
    finish_management(dialog)
    assert len(dialog.history) == 2
    dialog.timeline.selectRow(1)
    dialog.restore()
    finish_management(dialog)
    assert engine.cache.correction(text)["translated"] == "这是正文，速度提高10。"
    dialog.table.selectRow(0)
    finish_management(dialog)
    engine.correct(text, "其他窗口修改")
    dialog.editor.setText("过时编辑")
    dialog.save()
    finish_management(dialog)
    assert "已变化" in dialog.message.text()
    assert engine.cache.correction(text)["translated"] == "其他窗口修改"


def test_management_exclusion_and_close_ignores_late_query(panel, monkeypatch):
    import threading

    dialog = panel.correction_dialog
    dialog.open()
    finish_management(dialog)
    dialog.excluded = False
    monkeypatch.setattr(panel, "region_rect", lambda: QRect(dialog.geometry()))
    assert panel.settings_blocks_capture()
    dialog.excluded = True
    assert not panel.settings_blocks_capture()
    started, release = threading.Event(), threading.Event()

    def query():
        started.set()
        assert release.wait(2)
        return []

    observed = []
    dialog.submit(query, observed.append)
    assert started.wait(1)
    dialog.close()
    release.set()
    finish_management(dialog)
    assert observed == []


def test_manual_reload_runs_off_ui_thread_and_keeps_windows_reusable(panel, monkeypatch):
    import threading

    identities = []
    original = panel.engine.update_translation

    def reload(mode=None):
        identities.append(threading.get_ident())
        original(mode)

    monkeypatch.setattr(panel.engine, "update_translation", reload)
    panel.reload_terms()
    finish_management(panel.dictionary_dialog)
    assert identities and identities[0] != threading.get_ident()
    panel.dictionary_dialog.open()
    finish_management(panel.dictionary_dialog)
    assert panel.dictionary_dialog.pages[0].rows


def test_translation_mode_async_errors_restore_selection(panel):
    panel.translation_mode.setCurrentIndex(panel.translation_mode.findData("general"))
    finish_management(panel.dictionary_dialog)
    assert panel.engine.policy.mode == "general" and panel.translation_mode.isEnabled()
    panel.engine.override_glossary.write_text("broken", encoding="utf-8")
    panel.translation_mode.setCurrentIndex(panel.translation_mode.findData("umamusume"))
    finish_management(panel.dictionary_dialog)
    assert panel.engine.policy.mode == "general"
    assert panel.translation_mode.currentData() == "general" and panel.translation_mode.isEnabled()
    assert "重载失败" in panel.warning_label.text()


def test_dictionary_change_preserves_unrelated_selected_row_and_unsaved_correction(panel):
    engine = panel.engine
    engine.accept_ocr(engine.session, [TextLine("スキルを獲得", 1, (0, 0, 300, 25)),
                                      TextLine("関係ない文章", 1, (0, 100, 300, 125))], time.monotonic(), 1)
    for row, translated in zip(engine.rows, ("获得技能", "无关句子")):
        engine.complete_translation(row["key"], row["text"], result=translated)
    panel.table.selectRow(1)
    panel.correction.setText("尚未保存的人工编辑")
    selected = engine.rows[1]["id"]
    engine.edit_dictionary("terms", "save", "スキル", {"ja": "スキル", "zh": "能力"}, engine.dictionaries.revision())
    assert panel.table.currentRow() == 1 and panel.rows[1]["id"] == selected
    assert panel.rows[1]["translated"] == "无关句子"
    assert panel.correction.text() == "尚未保存的人工编辑"


def test_hidden_settings_receive_live_diagnostics_and_main_warnings(panel):
    panel.settings_dialog.hide()
    panel.receive({"type": "filter_stats", "session": panel.engine.session,
                   "version": panel.engine.version, "effective": 3, "filtered": 2, "manual_regions": 1})
    panel.receive({"type": "warning", "text": "测试警告"})
    panel.open_settings()
    assert "有效条目 3" in panel.filter_label.text()
    assert "测试警告" in panel.warning_label.text()


def test_settings_exclusion_failure_blocks_only_when_overlapping(panel, monkeypatch):
    panel.open_settings()
    panel.settings_dialog.excluded = False
    panel.excluded = True
    monkeypatch.setattr(panel, "region_rect", lambda: QRect(panel.settings_dialog.geometry()))
    assert not ui.ControlPanel.safe_overlay(panel)
    assert "设置窗口捕获排除失败" in panel.status_label.text()
    panel.settings_dialog.hide()
    assert ui.ControlPanel.safe_overlay(panel)
    panel.open_settings()
    panel.settings_dialog.excluded = True
    assert ui.ControlPanel.safe_overlay(panel)
    assert not ui.ControlPanel.safe_overlay(panel, unverified_exclusion=True)


@pytest.mark.parametrize("view_only", [False, True])
def test_ignore_selection_hides_and_restores_settings_on_cancel(panel, view_only):
    panel.open_settings()
    panel.ignore_selector(view_only=view_only)
    assert panel.selecting and not panel.settings_dialog.isVisible()
    panel.selector.reject()
    _APP.processEvents()
    assert not panel.selecting and panel.settings_dialog.isVisible()
    assert not panel.engine.online and panel.engine.model_commands.empty()


def test_shutdown_does_not_restore_settings_from_active_selector(panel, monkeypatch):
    panel.open_settings()
    panel.ignore_selector()
    monkeypatch.setattr(panel.engine, "shutdown", lambda **kwargs: {"errors": []})
    panel.shutdown_complete = False
    panel.close()
    panel.shutdown_thread.join(2)
    _APP.processEvents()
    assert panel.closing and not panel.settings_dialog.isVisible()


def test_bad_settings_are_reported_and_old_user_settings_get_new_defaults(tmp_path):
    import json
    import shutil

    from umaocr.core import ROOT

    (tmp_path / "config").mkdir()
    (tmp_path / "data").mkdir()
    shutil.copyfile(
        ROOT / "config/development.yaml", tmp_path / "config/development.yaml"
    )
    saved = {
        "ui": {"opacity": 47, "overlay_geometry": [20, 20, 600, 220]},
        "region": asdict(Region("one", (0, 0, 800, 600), (10, 10, 600, 300))),
    }
    path = tmp_path / "data/user-settings.json"
    path.write_text(json.dumps(saved), encoding="utf-8")
    config = load_settings(tmp_path)
    assert (
        config["ui"]["display_mode"] == "original"
        and config["ui"]["original_opacity"] == 82
    )
    assert (
        config["ui"]["opacity"] == 47
        and config["window_binding"]["relative_roi"] is None
    )
    saved["window_binding"] = {
        "enabled": True,
        "process_name": "UmamusumePrettyDerby_Jpn.exe",
        "relative_roi": [0, 0, 2, 1],
    }
    path.write_text(json.dumps(saved), encoding="utf-8")
    with pytest.raises(ValueError):
        load_settings(tmp_path)


def test_settings_safety_pause_preserves_running_and_resumes_when_hidden(panel, monkeypatch):
    panel.open_settings()
    panel.settings_dialog.excluded = False
    panel.excluded = True
    panel.subtitle.hide()
    panel.original.hide()
    monkeypatch.setattr(panel, "render_subtitle", lambda: None)
    monkeypatch.setattr(panel, "region_rect", lambda: QRect(panel.settings_dialog.geometry()))
    monkeypatch.setattr(panel, "safe_overlay", lambda **kwargs: ui.ControlPanel.safe_overlay(panel, **kwargs))
    panel.engine.running = True
    panel.guard_exclusion()
    assert panel.engine.running and panel.engine.suspended
    panel.settings_dialog.hide()
    panel.guard_exclusion()
    assert panel.engine.running and not panel.engine.suspended


def test_ignore_selection_applies_saves_and_restores_running(panel):
    import json

    panel.engine.running = True
    panel.open_settings()
    panel.ignore_selector()
    selector = panel.selector
    selector.selected.emit((2, 2, 10, 10))
    selector.accept()
    _APP.processEvents()
    assert panel.settings_dialog.isVisible() and panel.engine.running
    assert panel.engine.manual_boxes == [(2, 2, 10, 10)]
    saved = json.loads((panel.engine.root / "data/user-settings.json").read_text(encoding="utf-8"))
    assert saved["ignored_regions"] == [[2, 2, 10, 10]]


def test_ignore_controls_are_on_main_panel(panel):
    for button in (panel.add_ignore_button, panel.view_ignore_button, panel.clear_ignore_button):
        assert panel.centralWidget().isAncestorOf(button)
        assert not panel.settings_dialog.isAncestorOf(button)


@pytest.mark.parametrize("state,online,expected", [
    ("unloaded", False, "loading"), ("failed", False, "loading"),
    ("loading", False, "loading"), ("loaded", True, "loaded"),
])
def test_start_loads_unloaded_model_once_but_pause_does_not(panel, monkeypatch, state, online, expected):
    monkeypatch.setattr(panel.engine, "model_available", lambda model=None: True)
    panel.engine.model_state = state
    panel.engine.online = online
    panel.toggle_running()
    assert panel.engine.running and panel.engine.model_state == expected
    assert panel.engine.model_commands.qsize() == int(state in ("unloaded", "failed"))
    count = panel.engine.model_commands.qsize()
    panel.toggle_running()
    assert not panel.engine.running and panel.engine.model_commands.qsize() == count


def test_start_without_region_never_loads_model(panel):
    panel.engine.clear_region()
    panel.toggle_running()
    assert not panel.engine.running and panel.engine.model_commands.empty()


@pytest.mark.parametrize("state", ["unloading", "unload_failed"])
def test_start_waits_for_unload_to_finish(panel, state):
    panel.engine.model_state = state
    panel.toggle_running()
    assert not panel.engine.running and panel.engine.model_commands.empty()


@pytest.mark.parametrize("memory,expected", [(4096, "q4_k_m"), (8192, "q6_k"), (12288, "q8_0")])
def test_builtin_recommendation_preserves_existing_selection_and_edits(panel, memory, expected):
    manager = panel.model_management
    panel.config["translation"]["_model_selection_explicit"] = True
    previous = panel.config["translation"]["model"]
    panel.correction.setText("尚未保存")
    manager.receive_gpus([{"index": 0, "uuid": "GPU-one", "name": "Test", "memory_mib": memory}])
    assert manager.recommended == "hy-mt2:1.8b-" + expected
    assert panel.config["translation"]["model"] == previous
    assert panel.correction.text() == "尚未保存"
    assert manager.builtin_choice.count() == 7  # six choices and a group separator


def test_fresh_recommendation_only_applies_at_load_boundary(panel):
    manager = panel.model_management
    panel.config["translation"]["_model_selection_explicit"] = False
    previous = panel.config["translation"]["model"]
    manager.receive_gpus([{"index": 0, "uuid": "GPU-one", "name": "Test", "memory_mib": 8192}])
    assert manager.selected_builtin() == "hy-mt2:1.8b-q6_k"
    assert panel.config["translation"]["model"] == previous
    manager.apply_initial_recommendation()
    assert panel.config["translation"]["model"] == "hy-mt2:1.8b-q6_k"
    assert load_settings(panel.engine.root)["translation"]["model"] == "hy-mt2:1.8b-q6_k"
    assert not panel.engine.online and not panel.engine.service_used


def test_multigpu_choice_persists_and_loaded_gpu_cannot_change(panel):
    manager = panel.model_management
    devices = [{"index": i, "uuid": f"GPU-{i}", "name": f"Test {i}", "memory_mib": memory}
               for i, memory in enumerate((4096, 12288))]
    manager.receive_gpus(devices)
    assert manager.gpu_choice.currentData() == "GPU-1"
    manager.gpu_choice.setCurrentIndex(0)
    assert manager.recommended.endswith("q4_k_m")
    assert load_settings(panel.engine.root)["translation"]["gpu_uuid"] == "GPU-0"
    panel.engine.model_state = "loaded"
    manager.refresh()
    assert not manager.gpu_choice.isEnabled() and not manager.builtin_choice.isEnabled()
    manager.gpu_changed()
    assert panel.config["translation"]["gpu_uuid"] == "GPU-0"
    panel.engine.model_state = "unloaded"


def test_tier_download_and_selection_do_not_load_model(panel, monkeypatch):
    from umaocr.builtin_models import BUILTINS

    manager = panel.model_management
    target = "hy-mt2:7b-q6_k"
    manager.builtin_choice.setCurrentIndex(manager.builtin_choice.findData(target))
    calls = []
    monkeypatch.setattr(panel.engine, "request_model_import", lambda path, **kwargs: calls.append(kwargs))
    monkeypatch.setattr(ui.ModelDownloadDialog, "exec", lambda dialog: ui.QDialog.DialogCode.Accepted)
    manager.use_builtin()
    assert calls == [{"builtin": True, "download_source": "modelscope", "builtin_model": target}]
    weight = panel.engine.root / BUILTINS[target].path
    weight.parent.mkdir(parents=True, exist_ok=True)
    weight.touch()
    manager.use_builtin()
    assert panel.config["translation"]["model"] == target
    assert not panel.engine.online and not panel.engine.service_used
    assert manager.controls[target]["download"].text() == "当前使用"


@pytest.mark.parametrize("go_to_settings", [False, True])
def test_startup_missing_builtin_notice_buttons_and_once(panel, go_to_settings):
    manager = panel.model_management
    assert not manager.builtin_toggle.isChecked()
    manager.finish_startup_check(False)
    notice = panel.missing_builtin_notice
    assert notice.isVisible()
    assert {button.text() for button in notice.buttons()} == {"去设置", "知道了"}
    label = "去设置" if go_to_settings else "知道了"
    next(button for button in notice.buttons() if button.text() == label).click()
    QApplication.processEvents()
    assert not notice.isVisible()
    assert panel.settings_dialog.isVisible() is go_to_settings
    assert manager.builtin_toggle.isChecked() is go_to_settings
    if go_to_settings:
        assert panel.settings_dialog.tabs.currentIndex() == 0
        assert manager.builtin_body.isVisible()
    manager.finish_startup_check(False)
    assert panel.missing_builtin_notice is notice and not notice.isVisible()
    assert not panel.engine.online and not panel.engine.service_used


@pytest.mark.parametrize("api,has_builtin", [(True, False), (False, True), (True, True)])
def test_startup_builtin_notice_skipped_for_api_or_existing_file(panel, monkeypatch, api, has_builtin):
    panel.config["translation"]["backend"] = "api" if api else "local"
    monkeypatch.setattr(panel, "show_missing_builtin_notice", lambda: pytest.fail("unexpected notice"))
    panel.model_management.finish_startup_check(has_builtin)
    assert panel.model_management.startup_notice_checked
    # Toggling the backend later does not turn the startup check into a recurring prompt.
    panel.config["translation"]["backend"] = "local"
    panel.model_management.finish_startup_check(False)


def test_startup_notice_ignored_during_shutdown(panel, monkeypatch):
    monkeypatch.setattr(panel, "show_missing_builtin_notice", lambda: pytest.fail("closing notice"))
    panel.model_management.closing = True
    panel.model_management.finish_startup_check(False)


def test_compact_panel_preserves_records_and_draft(panel):
    QApplication.processEvents()
    compact = panel.geometry()
    assert not panel.records.isVisible() and not panel.more_panel.isVisible()
    panel.records_button.click()
    QApplication.processEvents()
    assert panel.table.isVisible()
    assert panel.width() > compact.width() and panel.height() > compact.height()
    panel.table.selectRow(0)
    panel.correction.setText("尚未保存")
    panel.records_button.click()
    QApplication.processEvents()
    assert panel.geometry() == compact
    panel.more_button.click()
    QApplication.processEvents()
    assert panel.model_load.isVisible() and panel.add_ignore_button.isVisible()
    panel.more_button.click()
    panel.records_button.click()
    assert panel.table.currentRow() == 0
    assert panel.correction.text() == "尚未保存"


def test_panel_run_state_and_theme(panel):
    for scheme in (Qt.ColorScheme.Light, Qt.ColorScheme.Dark):
        panel.apply_panel_theme(scheme)
        QApplication.processEvents()
        assert panel.start_button.isVisible()
    panel.config["window_binding"]["enabled"] = True
    panel.update_run_state()
    assert panel.run_state.text() == "等待游戏窗口"
    panel.config["window_binding"]["enabled"] = False
    panel.engine.running = True
    panel.update_run_state()
    assert panel.run_state.text() == "运行中"
    panel.engine.suspended = True
    panel.update_run_state()
    assert panel.run_state.text() == "自动暂挂"
    panel.start_button.click()
    assert panel.run_state.text() == "已暂停"
    assert "开始" in panel.start_button.text()


def test_hotkey_editor_persists_and_reverts_conflicts(panel):
    panel.hotkeys.change = lambda name, value: value != "F7"
    from PySide6.QtTest import QTest

    enabled, edit = panel.key_editors["toggle"]
    dialog = panel.settings_dialog
    dialog.tabs.setCurrentIndex(3)
    dialog.show()
    dialog.activateWindow()
    QApplication.processEvents()
    QTest.mouseClick(edit, Qt.MouseButton.LeftButton)
    QTest.keyClick(edit, Qt.Key.Key_G, Qt.KeyboardModifier.ControlModifier)
    assert "Ctrl+G" in panel.start_button.text()
    QTest.mouseClick(edit, Qt.MouseButton.LeftButton)
    QTest.keyClick(edit, Qt.Key.Key_Escape)
    assert dialog.isVisible() and not edit.hasFocus() and edit.text() == "Ctrl+G"
    QTest.mouseClick(edit, Qt.MouseButton.LeftButton)
    for button in (Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton):
        assert edit.hasFocus()
        QTest.mouseClick(edit, button)
        assert not edit.hasFocus() and edit.text() == "Ctrl+G"
        QTest.mouseClick(edit, Qt.MouseButton.LeftButton)
    assert panel.hotkeys.recorder("F7")
    assert edit.text() == "Ctrl+G" and panel.key_feedback.text()
    enabled.click()
    saved = json.loads((panel.engine.root / "data/user-settings.json").read_text(encoding="utf-8"))
    assert saved["ui"]["hotkeys"]["toggle"] == "Ctrl+G"
    assert saved["ui"]["disabled_hotkeys"] == ["select", "toggle"]
    assert "·" not in panel.start_button.text()
    enabled.click()
    assert "Ctrl+G" in panel.start_button.text()
