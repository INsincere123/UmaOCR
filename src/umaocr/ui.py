from __future__ import annotations

import logging
import threading
from dataclasses import asdict
from pathlib import Path

from PySide6.QtCore import QEvent, QRect, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizeGrip,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionButton,
    QStyleOptionViewItem,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .api_ui import ApiConfigDialog
from .binding import WindowBinding
from .builtin_models import BUILTINS
from .capture import monitor_for_window, native_monitors, native_screen_name
from .core import MIN_FONT_PX, Region, save_settings
from .management_ui import CorrectionDialog, DictionaryDialog
from .model_config import DEFAULT_MODEL
from .model_management_ui import ModelDownloadDialog, ModelManagement, ResetDialog
from .overlay import ExclusionProbe, OriginalOverlay
from .region_editor import RegionEditor
from .retranslation_ui import RetranslationDialog
from .settings_ui import HotkeyEdit, SettingsDialog
from .tracking import resolve_region
from .windows import DEFAULT_KEYS, KEYS, MODS, Hotkeys, exclude_capture

LOG = logging.getLogger(__name__)


class ModelComboBox(QComboBox):
    removeRequested = Signal(str)

    def __init__(self, can_remove, parent=None):
        super().__init__(parent)
        self.can_remove = can_remove
        self.pressed_remove = None
        self.setItemDelegate(ModelItemDelegate(self))
        self.view().viewport().installEventFilter(self)
        self.view().setToolTip("删除仅移除列表记录，保留原始 GGUF、缓存和人工修正")

    @staticmethod
    def button_rect(rect):
        return QRect(rect.right() - 59, rect.top() + 2, 56, max(0, rect.height() - 4))

    def eventFilter(self, watched, event):
        if watched is self.view().viewport() and event.type() in (QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonRelease):
            if event.button() == Qt.MouseButton.LeftButton:
                index = self.view().indexAt(event.position().toPoint())
                model = index.data(Qt.ItemDataRole.UserRole) if index.isValid() else None
                hit = model is not None and self.can_remove(model) and self.button_rect(self.view().visualRect(index)).contains(event.position().toPoint())
                if event.type() == QEvent.Type.MouseButtonPress and hit:
                    self.pressed_remove = model
                    return True
                if event.type() == QEvent.Type.MouseButtonRelease and self.pressed_remove is not None:
                    pressed, self.pressed_remove = self.pressed_remove, None
                    if hit and model == pressed:
                        self.hidePopup()
                        self.removeRequested.emit(model)
                    return True
        return super().eventFilter(watched, event)

    def hidePopup(self):
        self.pressed_remove = None
        super().hidePopup()


class ModelItemDelegate(QStyledItemDelegate):
    def paint(self, painter, option, index):
        combo = self.parent()
        model = index.data(Qt.ItemDataRole.UserRole)
        if not combo.can_remove(model):
            return super().paint(painter, option, index)
        text_option = QStyleOptionViewItem(option)
        text_option.rect.adjust(0, 0, -64, 0)
        super().paint(painter, text_option, index)
        button = QStyleOptionButton()
        button.rect = combo.button_rect(option.rect)
        button.text = "删除"
        button.state = QStyle.StateFlag.State_Enabled
        combo.style().drawControl(QStyle.ControlElement.CE_PushButton, button, painter, combo.view())

    def sizeHint(self, option, index):
        size = super().sizeHint(option, index)
        if self.parent().can_remove(index.data(Qt.ItemDataRole.UserRole)):
            size.setWidth(size.width() + 64)
            size.setHeight(max(size.height(), 28))
        return size


class IgnoreSelector(QDialog):
    selected = Signal(object)

    def __init__(
        self, screen, *, region, ignored_regions=(), view_only=False
    ):
        super().__init__()
        self.region = region
        self.ignored_regions = ignored_regions
        self.view_only = view_only
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setGeometry(screen.geometry())
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.origin = None
        self.selection = QRect()
        self.show()
        exclude_capture(self)

    def native_rect(self, box):
        region = self.region
        sx = self.width() / (region.monitor[2] - region.monitor[0])
        sy = self.height() / (region.monitor[3] - region.monitor[1])
        left, top, right, bottom = box
        return QRect(
            round(left * sx),
            round(top * sy),
            round((right - left) * sx),
            round((bottom - top) * sy),
        )

    def allowed_rect(self):
        region = self.region
        return self.native_rect(region.crop)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(0, 0, 0, 100))
        painter.setPen(QPen(QColor("#71dfc7"), 2))
        painter.drawRect(self.selection)
        painter.setPen(QPen(QColor("#71dfc7"), 2))
        painter.drawRect(self.allowed_rect())
        painter.setPen(QPen(QColor("#ff8979"), 2))
        for left, top, right, bottom in self.ignored_regions:
            x, y = self.region.crop[:2]
            rect = self.native_rect((x + left, y + top, x + right, y + bottom))
            painter.fillRect(rect, QColor(255, 70, 50, 85))
            painter.drawRect(rect)
        painter.setPen(Qt.GlobalColor.white)
        painter.drawText(
            30,
            40,
            "红框为忽略区域 · 点击或 Esc 关闭"
            if self.view_only
            else "在绿色识别区域内拖动添加忽略区域 · Esc 取消",
        )

    def mousePressEvent(self, event):
        if self.view_only:
            self.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton:
            self.origin = event.position().toPoint()

    def mouseMoveEvent(self, event):
        if self.origin is not None:
            self.selection = (
                QRect(self.origin, event.position().toPoint())
                .normalized()
                .intersected(self.allowed_rect())
            )
            self.update()

    def mouseReleaseEvent(self, event):
        if self.origin is None or event.button() != Qt.MouseButton.LeftButton:
            return
        self.selection = (
            QRect(self.origin, event.position().toPoint())
            .normalized()
            .intersected(self.allowed_rect())
        )
        device_name, monitor = monitor_for_window(int(self.winId()))
        r = self.selection
        sx = (monitor[2] - monitor[0]) / self.width()
        sy = (monitor[3] - monitor[1]) / self.height()
        if (
            device_name != self.region.screen
            or tuple(monitor) != self.region.monitor
        ):
            self.reject()
            return
        x, y = self.region.crop[:2]
        # Clamp rounding at fractional DPI to the exact native main-region edges.
        width = self.region.crop[2] - x
        height = self.region.crop[3] - y
        box = (
            max(0, round(r.x() * sx) - x),
            max(0, round(r.y() * sy) - y),
            min(width, round((r.x() + r.width()) * sx) - x),
            min(height, round((r.y() + r.height()) * sy) - y),
        )
        if r.isEmpty() or box[2] <= box[0] or box[3] <= box[1]:
            return
        self.selected.emit(box)
        self.accept()


class Subtitle(QWidget):
    changed = Signal()

    def __init__(self, settings):
        super().__init__()
        self.settings = settings
        self.drag_offset = None
        self.excluded = False
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 12, 16, 8)
        self.label = QLabel()
        self.label.setTextFormat(Qt.TextFormat.PlainText)
        self.label.setWordWrap(True)
        self.label.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        layout.addWidget(self.label)
        self.grip = QSizeGrip(self)
        layout.addWidget(self.grip, alignment=Qt.AlignmentFlag.AlignRight)
        self.setGeometry(*settings["overlay_geometry"])
        area = QApplication.primaryScreen().availableGeometry()
        if not any(
            screen.availableGeometry().contains(self.geometry())
            for screen in QApplication.screens()
        ):
            self.resize(
                min(self.width(), area.width()), min(self.height(), area.height())
            )
            self.move(
                area.left() + 20, max(area.top(), area.bottom() - self.height() - 20)
            )
        self.apply_style()

    def apply_style(self):
        visible = self.isVisible()
        flags = (
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        if self.settings["locked"]:
            flags |= Qt.WindowType.WindowTransparentForInput
        self.setWindowFlags(flags)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.grip.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.grip.setVisible(not self.settings["locked"])
        self.label.setStyleSheet(
            f"color: #f4f7fa; background: transparent; font-size: {self.settings['font_px']}px;"
        )
        self.setMinimumSize(220, 80)
        if visible:
            self.show()
        self.excluded = exclude_capture(self)
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setBrush(
            QColor(16, 21, 29, round(self.settings["opacity"] * 255 / 100))
        )
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawRoundedRect(self.rect(), 12, 12)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and not self.settings["locked"]:
            self.drag_offset = event.globalPosition().toPoint() - self.pos()

    def mouseMoveEvent(self, event):
        if self.drag_offset is not None:
            self.move(event.globalPosition().toPoint() - self.drag_offset)

    def mouseReleaseEvent(self, event):
        self.drag_offset = None
        self.changed.emit()

    def moveEvent(self, event):
        self.changed.emit()

    def resizeEvent(self, event):
        self.changed.emit()


class ControlPanel(QMainWindow):
    shutdown_finished = Signal(object)

    def __init__(self, config, engine, bus):
        super().__init__()
        self.config, self.engine, self.bus = config, engine, bus
        self.hidden = False
        self.overlay_blocked = False
        self.original_reason = ""
        self.rows = []
        self.selector = None
        self.selecting = False
        self.resume_after_selection = False
        self.restore_settings_after_selection = False
        self.user_paused = False
        self.closing = False
        self.shutdown_complete = False
        self.reset_scope = None
        self.shutdown_report = None
        self.shutdown_finished.connect(self.finish_shutdown)
        self.setWindowTitle("UmaOCR · 本地实时翻译 0.1")
        self.resize(480, 360)
        scroll = QScrollArea()
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setWidgetResizable(True)
        self.setCentralWidget(scroll)
        container = QWidget()
        container.setObjectName("panel")
        scroll.setWidget(container)
        layout = QVBoxLayout(container)
        layout.setContentsMargins(16, 12, 16, 12)
        layout.setSpacing(6)
        self.settings_dialog = SettingsDialog(self, exclude_capture)
        self.dictionary_dialog = DictionaryDialog(self, engine, exclude_capture)
        self.dictionary_dialog.changed.connect(lambda: self.set_term_warning(""))
        self.correction_dialog = CorrectionDialog(self, engine, exclude_capture)
        self.correction_edit_revision = 0
        self.correction_baseline = ""
        self.comparison_dialog = None
        translation = self.settings_dialog.pages["翻译"]
        subtitle_settings = self.settings_dialog.pages["字幕"]
        diagnostics = self.settings_dialog.pages["诊断"]
        header = QHBoxLayout()
        title = QLabel("UmaOCR")
        title.setObjectName("brand")
        header.addWidget(title, 1)
        self.settings_button = self.button(header, "设置…", self.open_settings)
        layout.addLayout(header)

        hero = QWidget()
        hero.setObjectName("hero")
        run = QHBoxLayout(hero)
        self.run_dot = QLabel("●")
        run.addWidget(self.run_dot)
        self.run_state = QLabel("等待初始化")
        self.run_state.setObjectName("state")
        run.addWidget(self.run_state, 1)
        self.start_button = self.button(run, "开始", self.toggle_running)
        self.start_button.setObjectName("primary")
        layout.addWidget(hero)
        self.more_panel = QWidget()
        more = QVBoxLayout(self.more_panel)
        more.setContentsMargins(0, 0, 0, 0)
        self.more_panel.hide()
        self.game_windows = QComboBox()
        self.game_windows.setPlaceholderText("自动查找游戏窗口")
        self.game_windows.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.binding_label = QLabel("等待绑定游戏窗口…")
        self.binding_label.setWordWrap(True)
        language = QGroupBox("翻译风格与词典")
        translation_row = QHBoxLayout(language)
        self.translation_mode = QComboBox()
        self.translation_mode.addItem("赛马娘 · 自然对白／游戏术语", "umamusume")
        self.translation_mode.addItem("通用 · 原始翻译提示", "general")
        self.translation_mode.setCurrentIndex(
            self.translation_mode.findData(engine.policy.mode)
        )
        self.translation_mode.currentIndexChanged.connect(self.translation_changed)
        translation_row.addWidget(self.translation_mode, 1)
        self.button(translation_row, "重载术语表", self.reload_terms)
        self.button(translation_row, "词典管理…", self.dictionary_dialog.open)
        translation.addWidget(language)
        model_row = QHBoxLayout()
        model_row.addWidget(QLabel("翻译模型"))
        self.model_choice = ModelComboBox(lambda model: model not in BUILTINS and model in engine.model_sources and engine.model_state in ("unloaded", "failed"))
        self.model_choice.removeRequested.connect(self.remove_local_model)
        for model in dict.fromkeys((config["translation"]["model"], DEFAULT_MODEL, *engine.model_sources)):
            source = engine.model_sources.get(model, "")
            label = self.model_label(model, source)
            self.model_choice.addItem(label, model)
            if source:
                self.model_choice.setItemData(self.model_choice.count() - 1, source, Qt.ItemDataRole.ToolTipRole)
        self.model_choice.currentIndexChanged.connect(self.model_changed)
        model_row.addWidget(self.model_choice, 1)
        self.translation_device = QComboBox()
        for label, value in (("自动（GPU 优先）", "auto"), ("仅 GPU", "GPU"), ("仅 CPU", "CPU")):
            self.translation_device.addItem(label, value)
        self.translation_device.setCurrentIndex(self.translation_device.findData(config["translation"].get("device", "auto")))
        self.translation_device.currentIndexChanged.connect(self.translation_device_changed)
        device_row = QHBoxLayout()
        device_row.addWidget(QLabel("运行设备"))
        device_row.addWidget(self.translation_device)
        device_row.addStretch()
        self.local_context = QSpinBox()
        self.local_context.setRange(1, 128)
        self.local_context.setSuffix(" K")
        self.local_context.setValue(config["translation"].get("local_context_k", 16))
        self.local_concurrency = QSpinBox()
        self.local_concurrency.setRange(1, min(16, self.local_context.value()))
        self.local_concurrency.setValue(config["translation"].get("local_concurrency", 8))
        for label, control in (("总上下文", self.local_context), ("并发数", self.local_concurrency)):
            device_row.addWidget(QLabel(label))
            device_row.addWidget(control)
            control.setKeyboardTracking(False)
            control.valueChanged.connect(self.local_capacity_changed)
        self.capacity_hint = QLabel()
        self.capacity_hint.setWordWrap(True)
        self.update_capacity_hint()
        import_row = QHBoxLayout()
        self.model_import = self.button(import_row, "导入本地模型…", self.import_local_model)
        self.model_cancel_import = self.button(import_row, "取消导入", engine.cancel_model_import)
        self.model_cancel_import.setEnabled(False)
        import_row.addStretch()
        self.model_refresh = self.button(model_row, "刷新列表", lambda: engine.request_model("list"))
        self.model_load = self.button(model_row, "加载", self.load_model)
        self.model_unload = self.button(model_row, "释放模型", lambda: engine.request_model("unload"))
        self.model_unload.setEnabled(False)
        self.model_choice.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        more.addLayout(model_row)
        self.model_missing = not engine.model_available()
        self.model_status = QLabel(
            "模型文件缺失 · 请在 设置 → 翻译 选择文件或下载"
            if self.model_missing else "本地翻译 · 开始时加载模型"
        )
        self.model_status.setTextFormat(Qt.TextFormat.PlainText)
        self.model_status.setWordWrap(True)
        self.model_status.setObjectName("summary")
        layout.addWidget(self.model_status)
        self.model_management = ModelManagement(self)
        self.api_dialog = None
        if config["translation"].get("backend") == "api":
            self.update_api_controls("unloaded")
        translation.addWidget(self.model_management)
        local = self.model_management.local_layout
        local.insertLayout(0, device_row)
        local.insertWidget(1, self.capacity_hint)
        local.insertLayout(2, import_row)
        self.reset_button = self.button(diagnostics, "重置…", self.reset_settings)
        ignored_controls = QHBoxLayout()
        self.add_ignore_button = self.button(ignored_controls, "添加忽略区域", self.add_ignored_region)
        self.view_ignore_button = self.button(ignored_controls, "查看忽略区域", self.view_ignored_regions)
        self.clear_ignore_button = self.button(ignored_controls, "清空忽略区域", self.clear_ignored_regions)
        self.ocr_detail_label = QLabel("等待首次完整检测…")
        self.ocr_detail_label.setWordWrap(True)
        diagnostics.addWidget(self.ocr_detail_label)
        more.addLayout(ignored_controls)
        binding_row = QHBoxLayout()
        binding_row.addWidget(QLabel("游戏窗口"))
        binding_row.addWidget(self.game_windows, 1)
        self.button(binding_row, "绑定游戏窗口", lambda: self.binding.bind())
        layout.addLayout(binding_row)
        layout.addWidget(self.binding_label)
        screens = QHBoxLayout()
        self.screens = QComboBox()
        for screen in QApplication.screens():
            self.screens.addItem(screen.name(), native_screen_name(screen))
        screens.addWidget(self.screens, 1)
        self.button(screens, "使用屏幕区域", lambda: self.binding.unbind())
        more.addLayout(screens)
        region = QHBoxLayout()
        region.addWidget(QLabel("识别区域"))
        self.region_label = QLabel("尚未选择区域")
        self.region_label.setWordWrap(True)
        region.addWidget(self.region_label, 1)
        self.select_button = self.button(region, "框选区域", self.select_region)
        layout.addLayout(region)
        style = QHBoxLayout()
        style.addWidget(QLabel("字幕模式"))
        self.display_mode = QComboBox()
        self.display_mode.addItem("原位置覆盖", "original")
        self.display_mode.addItem("固定字幕", "fixed")
        self.display_mode.setCurrentIndex(
            self.display_mode.findData(config["ui"]["display_mode"])
        )
        style.addWidget(self.display_mode, 1)
        actions = QHBoxLayout()
        self.hide_button = self.button(actions, "隐藏字幕", self.toggle_hidden)
        self.refresh_button = self.button(actions, "立即刷新", self.refresh)
        actions.addStretch()
        self.more_button = self.button(actions, "更多 ▾", self.toggle_more)
        self.more_button.setCheckable(True)
        self.lock_button = self.button(subtitle_settings, "", self.toggle_lock)
        font_row = QHBoxLayout()
        self.font_label = QLabel()
        font_row.addWidget(self.font_label)
        self.font_size = QSpinBox()
        self.font_size.setRange(MIN_FONT_PX, 48)
        self.font_size.setValue(config["ui"][self.font_setting_key()])
        font_row.addWidget(self.font_size)
        subtitle_settings.addLayout(font_row)
        self.original_style = QComboBox()
        for label, key in (("智能原生", "native"), ("简洁取色", "simple"),
                           ("毛玻璃", "glass"), ("经典覆盖", "classic")):
            self.original_style.addItem(label, key)
        self.original_style.setCurrentIndex(
            self.original_style.findData(config["ui"].get("original_style", "native"))
        )
        subtitle_settings.addWidget(QLabel("原位置样式"))
        subtitle_settings.addWidget(self.original_style)
        self.opacity_label = QLabel()
        subtitle_settings.addWidget(self.opacity_label)
        self.opacity = QSlider(Qt.Orientation.Horizontal)
        self.opacity.setRange(20, 100)
        self.opacity.setValue(
            config["ui"]["original_opacity"]
            if config["ui"]["display_mode"] == "original"
            else config["ui"]["opacity"]
        )
        subtitle_settings.addWidget(self.opacity)
        layout.addLayout(style)
        layout.addLayout(actions)
        layout.addWidget(self.more_panel)
        self.records = QWidget()
        records = QVBoxLayout(self.records)
        records.setContentsMargins(0, 0, 0, 0)
        self.records.hide()
        self.records_button = QPushButton("▸  翻译记录")
        self.records_button.setObjectName("records")
        self.records_button.setCheckable(True)
        self.records_button.toggled.connect(self.toggle_records)
        self.compact_geometry = None
        self.expanded_size = None
        self.table = QTableWidget(0, 3)
        self.table.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored)
        self.table.setMinimumHeight(100)
        self.table.setHorizontalHeaderLabels(["原文", "中文 / 状态", "来源"])
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setColumnWidth(0, 280)
        self.table.setColumnWidth(1, 340)
        self.table_layout_context = None
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        records.addWidget(self.table, 1)
        retranslate_row = QHBoxLayout()
        self.retranslate_button = self.button(retranslate_row, "重译选中句", self.retranslate_selected)
        self.compare_button = self.button(retranslate_row, "译文对照…", self.open_comparison)
        self.retranslation_status = QLabel()
        self.retranslation_status.setWordWrap(True)
        self.retranslation_status.setTextFormat(Qt.TextFormat.PlainText)
        retranslate_row.addWidget(self.retranslation_status, 1)
        records.addLayout(retranslate_row)
        edit_row = QHBoxLayout()
        self.correction = QLineEdit()
        self.correction.setPlaceholderText("选择上方条目，在此输入正确中文")
        edit_row.addWidget(self.correction)
        self.button(edit_row, "保存人工修正", self.save_correction)
        self.button(edit_row, "修正记录…", self.open_corrections)
        records.addLayout(edit_row)
        self.status_label = QLabel("正在初始化…")
        self.status_label.setWordWrap(True)
        self.status_label.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.status_label)
        self.filter_label = QLabel("有效条目 0 个 · 过滤 0 行 · 忽略区域 0 个")
        self.filter_label.setWordWrap(True)
        diagnostics.addWidget(self.filter_label)
        self.metrics_label = QLabel(
            "检测 0 · 识别 0 · 翻译请求 0"
        )
        self.metrics_label.setWordWrap(True)
        diagnostics.addWidget(self.metrics_label)
        self.timing_label = QLabel(
            "耗时从程序检测到变化开始计算；游戏真实出现时间尚未标注。"
        )
        self.timing_label.setWordWrap(True)
        diagnostics.addWidget(self.timing_label)
        self.performance_label = QLabel("分阶段统计：等待样本。首片段不适用（完整返回）。")
        self.performance_label.setWordWrap(True)
        diagnostics.addWidget(self.performance_label)
        performance_actions = QHBoxLayout()
        self.performance_clear = QPushButton("清空性能统计")
        self.performance_clear.clicked.connect(self.clear_performance)
        performance_actions.addWidget(self.performance_clear)
        self.performance_export = QPushButton("导出性能报告")
        self.performance_export.clicked.connect(self.export_performance)
        performance_actions.addWidget(self.performance_export)
        diagnostics.addLayout(performance_actions)
        self.warning_label = QLabel()
        self.term_warning = ""
        self.warning_label.setWordWrap(True)
        self.warning_label.setObjectName("warning")
        layout.addWidget(self.warning_label)
        if engine.cache is None:
            self.warning_label.setText(
                "缓存不可用，自动缓存与人工修正无法保存。请检查 data 目录权限。"
            )
        if engine.policy_error:
            self.set_term_warning(
                f"术语表不可用：{engine.policy_error}，请修复后重载或切换通用模式"
            )
        layout.addWidget(self.records_button)
        layout.addWidget(self.records, 1)
        layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.apply_panel_theme()
        QApplication.styleHints().colorSchemeChanged.connect(self.apply_panel_theme)
        self.warning_label.setVisible(bool(self.warning_label.text()))
        self.subtitle = Subtitle(config["ui"])
        self.original = OriginalOverlay()
        self.probe = ExclusionProbe(self)
        self.probe.finished.connect(self.probe_finished)
        self.binding = WindowBinding(self)
        self.display_mode.currentIndexChanged.connect(self.display_mode_changed)
        self.correction.installEventFilter(self)
        self.table.installEventFilter(self)
        self.subtitle.changed.connect(self.remember_geometry)
        self.font_size.valueChanged.connect(self.style_changed)
        self.original_style.currentIndexChanged.connect(self.style_changed)
        self.opacity.valueChanged.connect(self.style_changed)
        self.table.itemSelectionChanged.connect(self.row_selected)
        self.update_lock_label()
        bus.event.connect(self.receive)
        self.show()
        self.excluded = exclude_capture(self)
        self.key_values = {**DEFAULT_KEYS, **self.config["ui"].get("hotkeys", {})}
        self.disabled_keys = set(self.config["ui"].get("disabled_hotkeys", ["select"]))
        for name, default in DEFAULT_KEYS.items():
            if not self.key_values[name]:
                self.disabled_keys.add(name)
                self.key_values[name] = default
        self.key_warning = QLabel()
        self.key_warning.setWordWrap(True)
        layout.addWidget(self.key_warning)
        self.hotkeys = Hotkeys(
            QApplication.instance(),
            {
                "toggle": self.toggle_running,
                "hide": self.toggle_hidden,
                "refresh": self.refresh,
                "select": self.select_region,
            },
            LOG.warning, int(self.winId()), self.enabled_keys(),
        )
        self.setup_hotkeys()
        QApplication.instance().screenAdded.connect(self.display_changed)
        QApplication.instance().screenRemoved.connect(self.display_changed)
        for screen in QApplication.screens():
            screen.geometryChanged.connect(self.display_changed)
            screen.logicalDotsPerInchChanged.connect(self.display_changed)
        self.guard = QTimer(self)
        self.guard.timeout.connect(self.guard_exclusion)
        self.guard.start(200)
        self.performance_summary_revision = None
        self.performance_label.installEventFilter(self)
        self.performance_timer = QTimer(self)
        self.performance_timer.timeout.connect(self.refresh_visible_performance)
        self.performance_timer.start(1000)
        self.restore_region()
        self.binding.poll()
        if not self.binding.enabled:
            self.binding.label("屏幕区域模式 · 不跟随游戏窗口")
        self.update_run_state()
        self.update_retranslation_controls()

    def enabled_keys(self):
        return {n: "" if n in self.disabled_keys else self.key_values[n] for n in DEFAULT_KEYS}

    def setup_hotkeys(self):
        page = self.settings_dialog.pages["快捷键"]
        page.addWidget(QLabel("点击键位后直接按键，按 Esc 或点击鼠标取消录入。取消勾选可停用并保留键位。"))
        page.addWidget(QLabel("支持功能键（F12 除外），字母和数字须搭配 Ctrl、Alt 或 Shift。"))
        self.key_feedback = QLabel()
        self.key_feedback.setWordWrap(True)
        self.key_editors = {}
        for name, title in zip(DEFAULT_KEYS, ("开始／暂停", "隐藏／显示字幕", "立即刷新", "重新框选"), strict=True):
            row = QHBoxLayout()
            enabled = QCheckBox(title)
            enabled.setChecked(name not in self.disabled_keys)
            edit = HotkeyEdit(self.key_values[name])
            edit.setAccessibleName(title)
            row.addWidget(enabled, 1)
            row.addWidget(edit, 1)
            self.key_editors[name] = (enabled, edit)
            enabled.clicked.connect(lambda checked, n=name: self.apply_key(n, self.key_values[n]))
            edit.recorded.connect(lambda value, n=name: self.apply_key(n, value))
            page.addLayout(row)
        self.hotkeys.recorder = self.record_registered_key
        page.addWidget(self.key_feedback)
        self.update_key_labels()

    def record_registered_key(self, value):
        for _, edit in self.key_editors.values():
            if edit.hasFocus():
                edit.finish(value)
                return True
        return False

    def apply_key(self, name, value):
        enabled, edit = self.key_editors[name]
        prefix, _, base = value.rpartition("+")
        if base not in KEYS or prefix not in MODS or (not prefix and len(base) == 1):
            self.key_feedback.setText("不支持该按键组合，已保留原键位。")
            return
        if not self.hotkeys.change(name, value if enabled.isChecked() else ""):
            self.key_feedback.setText(f"{value} 不可用，请检查快捷键冲突。已保留原设置。")
            enabled.setChecked(name not in self.disabled_keys)
            return
        if enabled.isChecked():
            self.disabled_keys.discard(name)
        else:
            self.disabled_keys.add(name)
        self.key_values[name] = edit.value = value
        edit.setText(value)
        self.config["ui"].update(hotkeys=self.key_values.copy(), disabled_hotkeys=sorted(self.disabled_keys))
        self.key_feedback.clear()
        self.update_key_labels()
        self.persist()

    def update_key_labels(self):
        active = getattr(self.hotkeys, "bindings", self.enabled_keys())
        for name, button, label in (
            ("toggle", self.start_button, "暂停" if self.engine.running else "开始"),
            ("hide", self.hide_button, "显示字幕" if self.hidden else "隐藏字幕"),
            ("refresh", self.refresh_button, "立即刷新"),
            ("select", self.select_button, "框选区域"),
        ):
            button.setText(f"{label} · {active[name]}" if active.get(name) else label)
        failed = [self.key_values[n] for n in DEFAULT_KEYS if n not in active]
        self.key_warning.setText("快捷键注册失败：" + "、".join(failed) if failed else "")
        self.key_warning.setVisible(bool(failed))

    def update_run_state(self):
        engine = self.engine
        self.update_key_labels()
        if engine.running:
            state = "自动暂挂" if engine.suspended else "运行中"
        elif self.binding.enabled and not self.binding.current:
            state = "等待游戏窗口"
        elif not engine.region:
            state = "请框选区域"
        else:
            state = "已暂停" if self.user_paused else "已就绪"
        if state == "已就绪" and self.model_missing:
            state = "需要翻译模型"
        if state != self.run_state.text():
            self.run_state.setText(state)
            color = {"运行中": "#16ad72", "已就绪": "#398ee6", "已暂停": "#9299a3"}.get(state, "#db9324")
            self.run_dot.setStyleSheet(f"color: {color}; font-size: 15px;")

    def toggle_more(self, checked):
        self.more_panel.setVisible(checked)
        self.more_button.setText("收起 ▴" if checked else "更多 ▾")
        if checked:
            QTimer.singleShot(0, self, lambda: self.centralWidget().ensureWidgetVisible(self.more_panel))

    def toggle_records(self, expanded):
        self.records.setVisible(expanded)
        self.records_button.setText("▾  翻译记录" if expanded else "▸  翻译记录")
        if self.isMaximized() or self.isFullScreen():
            return
        target = self.geometry()
        if expanded:
            self.compact_geometry = self.geometry()
            if self.expanded_size:
                target.setSize(self.expanded_size.expandedTo(self.size()))
            else:
                target.setWidth(max(900, self.width()))
                target.setHeight(max(650, self.height()))
        elif self.compact_geometry:
            self.expanded_size = self.size()
            target = self.compact_geometry
        bounds = self.screen().availableGeometry()
        frame = self.windowHandle().frameMargins()
        bounds = bounds.marginsRemoved(frame)
        target.setSize(target.size().boundedTo(bounds.size()))
        target.moveLeft(max(bounds.left(), min(target.left(), bounds.right() - target.width() + 1)))
        target.moveTop(max(bounds.top(), min(target.top(), bounds.bottom() - target.height() + 1)))
        self.setGeometry(target)

    def apply_panel_theme(self, scheme=None):
        dark = (scheme or QApplication.styleHints().colorScheme()) == Qt.ColorScheme.Dark
        bg, card, edge, ink, muted, accent, hover, warn = (
            ("#202020", "#2d2d2d", "#464646", "#fafafa", "#cecece", "#0067b8", "#383838", "#ffba87")
            if dark else
            ("#f5f6f8", "#ffffff", "#dcdfe4", "#19212b", "#535e6b", "#0067b8", "#eaf2fb", "#993b10")
        )
        self.centralWidget().widget().setStyleSheet(f"""
            #panel {{ background: {bg}; }}
            QLabel {{ color: {ink}; }}
            #brand {{ font-size: 19px; font-weight: 600; }}
            #hero {{ background: {card}; border: 1px solid {edge}; border-radius: 9px; }}
            #state {{ font-size: 17px; font-weight: 600; }}
            #summary {{ color: {muted}; }}
            #warning {{ color: {warn}; }}
            QPushButton, QComboBox, QLineEdit, QTableWidget {{
                background: {card}; color: {ink}; border: 1px solid {edge}; border-radius: 5px;
            }}
            QPushButton, QComboBox, QLineEdit {{ padding: 5px 9px; }}
            QPushButton:hover, QPushButton:checked {{ background: {hover}; }}
            QPushButton:focus, QLineEdit:focus, QComboBox:focus {{ border-color: {accent}; }}
            QPushButton:disabled, QComboBox:disabled {{ color: {muted}; background: {bg}; }}
            #primary {{ background: {accent}; color: white; padding: 8px 22px; border: none; }}
            #primary:hover {{ background: #005a9e; }}
            #primary:pressed {{ background: #004578; }}
            #records {{ text-align: left; font-weight: 600; padding: 8px; }}
        """)

    def refresh_visible_performance(self):
        if not self.closing and self.performance_label.isVisible():
            self.refresh_performance()

    def refresh_performance(self):
        if self.closing:
            return
        revision, report = self.engine.performance.summary(self.performance_summary_revision)
        if report is None:
            return
        self.performance_summary_revision = revision

        def show(stats):
            if not stats or not stats["count"]:
                return "无样本"
            return f"{stats['p50_ms']:.1f}/{stats['p95_ms']:.1f} ms（{stats['count']}）"

        labels = {"term_match_ms": "术语", "dependencies_ms": "依赖", "prompt_prepare_ms": "提示准备（含术语）",
                  "prompt_build_ms": "提示构造（扣除术语）",
                  "request_ms": "实际请求"}
        parts = [f"最近 {report['completed']} 条 · P50/P95（样本数）",
                 "画面变化至首条 UI 应用：" + show(report["first_ui_per_change"])]
        parts.extend(f"{label}：{show(report['stages'].get(key))}" for key, label in labels.items())
        stages = {"detect_to_ocr_ms": "变化至 OCR", "ocr_execution_ms": "OCR 执行", "stable_wait_ms": "OCR 至就绪",
                  "queue_ms": "就绪至请求（含限流）", "validation_ms": "校验与结果处理",
                  "ui_apply_ms": "结果至 UI", "end_to_end_ms": "端到端"}
        names = {"automatic": "普通", "cache": "缓存", "manual": "重译"}
        for kind, group in report["groups"].items():
            parts.append(names.get(kind, kind) + "：" + " · ".join(
                f"{label} {show(group[key])}" for key, label in stages.items() if key in group))
        outcomes = report["outcomes_since_clear"]
        parts.append("失败 {} · 过期 {} · 冷却/延期 {} · 取消 {}".format(
            outcomes.get("failed", 0), outcomes.get("expired", 0), outcomes.get("deferred", 0), outcomes.get("cancelled", 0)))
        parts.append("各阶段可能重叠，不相加；UI 应用不等于屏幕实际呈现。首片段不适用。")
        self.performance_label.setText("\n".join(parts))

    def clear_performance(self):
        self.engine.performance.clear()
        self.refresh_performance()

    def export_performance(self):
        folder = self.engine.root / "reports"
        try:
            folder.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            QMessageBox.warning(self, "性能报告导出失败", str(error))
            return
        path, _ = QFileDialog.getSaveFileName(self, "导出性能报告", str(folder / "performance.json"), "JSON (*.json)")
        if path:
            try:
                self.engine.performance.export(Path(path), self.config)
            except OSError as error:
                QMessageBox.warning(self, "性能报告导出失败", str(error))

    def open_settings(self):
        if self.closing or self.selecting:
            return
        self.settings_dialog.show()
        self.settings_dialog.raise_()
        self.settings_dialog.activateWindow()
        self.guard_exclusion()

    @staticmethod
    def button(layout, text, action):
        button = QPushButton(text)
        button.clicked.connect(action)
        layout.addWidget(button)
        return button

    def set_status(self, text):
        self.status_label.setText(text)
        LOG.info(text)

    def hotkey_warning(self, text):
        if text not in self.warning_label.text():
            self.warning_label.setText(
                (self.warning_label.text() + "\n" + text).strip()[-2000:]
            )
        LOG.warning(text)
        self.warning_label.setVisible(bool(self.warning_label.text()))

    def restore_region(self):
        saved = self.config.get("region")
        if not saved:
            return
        try:
            region = Region(
                saved["screen"], tuple(saved["monitor"]), tuple(saved["crop"])
            )
            if native_monitors().get(region.screen) != region.monitor:
                raise ValueError("已保存区域的显示器配置发生变化，请重新框选")
            self.apply_region(region, restore=True)
        except (ValueError, KeyError, TypeError) as error:
            self.engine.clear_region()
            self.config["region"] = None
            self.set_status(str(error))

    def region_rect(self):
        region = self.engine.region
        if region is None:
            return QRect()
        screen = next(
            (
                screen
                for screen in QApplication.screens()
                if native_screen_name(screen) == region.screen
            ),
            None,
        )
        if screen is None:
            return QRect()
        geometry = screen.geometry()
        sx = geometry.width() / (region.monitor[2] - region.monitor[0])
        sy = geometry.height() / (region.monitor[3] - region.monitor[1])
        left, top, right, bottom = region.crop
        return QRect(
            geometry.x() + round(left * sx),
            geometry.y() + round(top * sy),
            round((right - left) * sx),
            round((bottom - top) * sy),
        )

    def safe_overlay(self, force_outside=False, unverified_exclusion=False):
        area = self.region_rect()
        if (
            self.subtitle.isVisible()
            and (not self.subtitle.excluded or force_outside)
            and area.intersects(self.subtitle.geometry())
        ):
            for screen in QApplication.screens():
                available = screen.availableGeometry()
                for x, y in (
                    (available.left(), available.top()),
                    (available.right() - self.subtitle.width(), available.top()),
                    (available.left(), available.bottom() - self.subtitle.height()),
                    (
                        available.right() - self.subtitle.width(),
                        available.bottom() - self.subtitle.height(),
                    ),
                ):
                    candidate = QRect(
                        x, y, self.subtitle.width(), self.subtitle.height()
                    )
                    if available.contains(candidate) and not area.intersects(candidate):
                        self.subtitle.move(x, y)
                        self.set_status("已将固定字幕移到识别区域外")
                        return self.safe_overlay(force_outside, unverified_exclusion)
            self.subtitle.hide()
            self.set_status("固定字幕没有可用位置；请缩小识别区域或使用另一显示器")
            return False
        if (
            not self.binding.enabled
            and self.isVisible()
            and (not self.excluded or unverified_exclusion)
            and area.intersects(self.geometry())
        ):
            self.set_status("控制面板捕获排除失败，请将面板移到识别区域外")
            return False
        if not self.binding.enabled and self.settings_blocks_capture(unverified_exclusion):
            self.set_status("设置窗口捕获排除失败，请将设置窗口移到识别区域外或关闭设置")
            return False
        return True

    def settings_blocks_capture(self, unverified_exclusion=False):
        return any(
            settings.isVisible()
            and (not settings.excluded or unverified_exclusion)
            and self.region_rect().intersects(settings.geometry())
            for settings in (self.settings_dialog, self.dictionary_dialog, self.correction_dialog,
                             self.comparison_dialog) if settings is not None
        )

    def guard_exclusion(self):
        if self.closing:
            return
        self.binding.poll()
        self.render_subtitle()
        probe_result = None
        if self.engine.region:
            dpi = self.binding.current.dpi if self.binding.current else 96
            probe_result = self.probe.results.get(
                self.probe.key(self.engine.region, dpi)
            )
        unverified = bool(
            probe_result
            and not probe_result[0]
            and self.config["ui"]["display_mode"] == "original"
        )
        self.overlay_blocked = not self.safe_overlay(
            force_outside=unverified, unverified_exclusion=unverified
        )
        if not self.binding.enabled:
            self.engine.suspend_capture(self.probe.busy or self.overlay_blocked)
            if self.engine.running and self.overlay_blocked and not self.settings_blocks_capture(unverified):
                self.engine.set_running(False)
        self.update_run_state()
        self.update_retranslation_controls()

    def select_region(self):
        if self.selecting:
            return
        limit = None
        if self.binding.enabled:
            snapshot = self.binding.current
            if snapshot is None:
                self.set_status("请等待游戏主窗口出现后框选")
                return
            try:
                limit = resolve_region(
                    (0, 0, 1, 1), snapshot.client, self.binding.provider.monitors()
                )
            except ValueError as error:
                self.set_status(str(error))
                return
        screen = next(
            (
                screen
                for screen in QApplication.screens()
                if native_screen_name(screen)
                == (limit.screen if limit else self.screens.currentData())
            ),
            None,
        )
        if screen is None:
            self.set_status("显示器不存在，请重新选择")
            return
        self.resume_after_selection = self.engine.running
        self.hide_management_for_selection()
        self.engine.set_running(False)
        self.selecting = True
        self.subtitle.hide()
        self.original.hide()
        self.selector = RegionEditor(
            screen, limit=limit, snapshot=self.binding.current if limit else None,
            game=self.engine.policy.mode == "umamusume",
        )
        self.selector.selected.connect(self.apply_region)
        self.selector.finished.connect(self.selection_finished)

    def selection_finished(self, result):
        self.selecting = False
        resume = self.resume_after_selection
        self.resume_after_selection = False
        self.selector = None
        if self.restore_settings_after_selection and not self.closing:
            self.settings_dialog.show()
            self.settings_dialog.raise_()
        self.restore_settings_after_selection = False
        if not self.closing:
            for dialog in getattr(self, "restore_management_after_selection", []):
                dialog.show()
        self.restore_management_after_selection = []
        if resume and self.engine.region and self.safe_overlay():
            self.engine.set_running(True)

    def hide_management_for_selection(self):
        self.restore_management_after_selection = [dialog for dialog in
            (self.dictionary_dialog, self.correction_dialog) if dialog.isVisible()]
        for dialog in self.restore_management_after_selection:
            dialog.hide()

    def apply_region(self, region, divider_ratio=None, *, restore=False):
        had_ignored = bool(self.engine.manual_boxes)
        saved_boxes = self.config.get("ignored_regions", []) if restore else []
        if not restore and self.binding.enabled:
            try:
                self.binding.set_roi(region, divider_ratio)
            except ValueError as error:
                self.set_status(str(error))
                return
        else:
            if not restore:
                self.config["window_binding"]["screen_divider_ratio"] = divider_ratio
            self.engine.set_region(region, ignored_regions=saved_boxes)
        self.config["region"] = asdict(region)
        left, top, right, bottom = region.crop
        self.region_label.setText(f"{right - left} × {bottom - top} · 起点 ({left}, {top}) · {region.screen}")
        self.region_label.setToolTip("区域尺寸按原生像素显示")
        self.persist()
        if had_ignored and not restore:
            self.set_status("识别区域已更新，原忽略区域已清空")

    def ignore_selector(self, *, view_only=False):
        if self.selecting:
            return
        region = self.engine.region
        if region is None:
            self.set_status("请先框选识别区域")
            return
        screen = next(
            (
                screen
                for screen in QApplication.screens()
                if native_screen_name(screen) == region.screen
            ),
            None,
        )
        if screen is None:
            self.display_changed()
            return
        self.restore_settings_after_selection = self.settings_dialog.isVisible()
        self.settings_dialog.hide()
        self.hide_management_for_selection()
        self.resume_after_selection = self.engine.running
        self.engine.set_running(False)
        self.selecting = True
        self.subtitle.hide()
        self.original.hide()
        self.selector = IgnoreSelector(
            screen,
            region=region,
            ignored_regions=self.engine.manual_boxes,
            view_only=view_only,
        )
        if not view_only:
            self.selector.selected.connect(self.apply_ignored_region)
        self.selector.finished.connect(self.selection_finished)

    def add_ignored_region(self):
        self.ignore_selector()

    def view_ignored_regions(self):
        self.ignore_selector(view_only=True)

    def apply_ignored_region(self, box):
        self.engine.set_ignored_regions([*self.engine.manual_boxes, box])
        self.persist()

    def clear_ignored_regions(self):
        if self.selecting:
            return
        if self.engine.region is None:
            self.set_status("尚无识别区域或忽略区域")
            return
        self.engine.set_ignored_regions([])
        self.persist()

    def toggle_running(self):
        if self.selecting:
            return
        starting = not self.engine.running
        if starting and not self.safe_overlay():
            return
        if starting and self.engine.model_state == "switching":
            self.set_status("请等待翻译服务切换完成")
            return
        if starting:
            self.model_management.apply_initial_recommendation()
        if starting and self.engine.model_state in ("importing", "downloading", "removing", "detecting"):
            self.set_status("请等待模型导入完成，或取消导入")
            return
        if starting and self.engine.model_state in ("unloading", "unload_failed"):
            self.set_status("请等待模型卸载完成后再开始" if self.engine.model_state == "unloading" else "请先重试卸载模型，再点击开始")
            return
        if self.engine.set_running(starting):
            self.user_paused = not starting
            if starting and not self.engine.online:
                self.load_model()
        self.update_run_state()

    def refresh(self):
        if not self.selecting and self.safe_overlay():
            self.engine.refresh()

    def reconnect(self):
        self.load_model()

    def load_model(self):
        self.model_management.apply_initial_recommendation()
        if not self.engine.model_available():
            self.show_translation_settings()
            self.set_status("模型文件缺失，请在 设置 → 翻译 选择文件或下载模型；词典和人工译文仍可使用")
            return
        self.engine.request_model("load")

    def show_missing_builtin_notice(self):
        notice = QMessageBox(self)
        self.missing_builtin_notice = notice
        notice.setWindowTitle("未找到内置翻译模型")
        notice.setIcon(QMessageBox.Icon.Information)
        notice.setText("未找到内置翻译模型文件。可前往设置下载，或选择已有的内置模型文件。")
        settings = notice.addButton("去设置", QMessageBox.ButtonRole.AcceptRole)
        dismiss = notice.addButton("知道了", QMessageBox.ButtonRole.RejectRole)
        notice.setDefaultButton(dismiss)
        notice.setEscapeButton(dismiss)

        def finished(_):
            if notice.clickedButton() is settings:
                self.model_management.builtin_toggle.setChecked(True)
                self.show_translation_settings()

        notice.finished.connect(finished)
        notice.open()

    def show_translation_settings(self):
        self.settings_dialog.tabs.setCurrentIndex(0)
        self.settings_dialog.show()
        self.settings_dialog.raise_()

    def api_notice(self):
        if self.config["translation"].get("api_notice_accepted"):
            return True
        return QMessageBox.question(
            self, "启用 API 翻译", "识别出的文本与相关翻译提示将发送到所配置的服务。是否启用？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        ) == QMessageBox.StandardButton.Yes

    def api_toggled(self, enabled):
        try:
            if enabled:
                if not self.api_notice():
                    return
                from .api_translation import read_key

                try:
                    configured = bool(read_key(self.engine.root))
                except (OSError, ValueError):
                    configured = False
                if not configured:
                    self.configure_api(enable=True, notice_accepted=True)
                    return
            self.engine.request_backend("api" if enabled else "local", notice_accepted=enabled)
        except (ValueError, OSError) as error:
            self.set_status(str(error))
        finally:
            self.model_management.refresh()

    def configure_api(self, checked=False, *, enable=False, notice_accepted=False):
        if self.api_dialog and self.api_dialog.worker and self.api_dialog.worker.is_alive():
            self.set_status("请等待上次 API 测试结束")
            return
        if self.api_dialog:
            self.api_dialog.deleteLater()
        dialog = ApiConfigDialog(self)
        self.api_dialog = dialog
        if dialog.exec() != QDialog.DialogCode.Accepted:
            dialog.key.clear()
            return
        try:
            api, key = dialog.values()
            self.engine.request_backend(
                "api" if enable else self.config["translation"].get("backend", "local"),
                api, key=key, notice_accepted=notice_accepted,
                advanced=dialog.advanced_values(),
            )
        except (ValueError, OSError) as error:
            self.set_status(str(error))
        finally:
            dialog.key.clear()

    def update_api_controls(self, state):
        api = self.config["translation"].get("backend") == "api"
        editable = state in ("unloaded", "failed")
        self.model_choice.setEnabled(editable and not api)
        self.translation_device.setEnabled(editable and not api)
        self.local_context.setEnabled(editable and not api)
        self.local_concurrency.setEnabled(editable and not api)
        self.update_capacity_hint()
        self.model_import.setEnabled(state == "unloaded" and not api)
        self.model_load.setText("连接 API" if api else "加载")
        self.model_unload.setText("断开 API" if api else "释放模型")
        self.model_refresh.setEnabled(not api and state not in ("loading", "unloading", "importing", "removing", "downloading", "detecting", "switching"))
        self.model_choice.blockSignals(True)
        marker = "__api_translation__"
        index = self.model_choice.findData(marker)
        if api:
            if index < 0:
                self.model_choice.addItem("", marker)
                index = self.model_choice.findData(marker)
            self.model_choice.setItemText(index, "API · " + self.config["translation"]["api"]["model"])
            self.model_choice.setCurrentIndex(index)
        else:
            if index >= 0:
                self.model_choice.removeItem(index)
                self.model_choice.setCurrentIndex(self.model_choice.findData(self.config["translation"]["model"]))
        self.model_choice.blockSignals(False)
        if api:
            labels = {"unloaded": "未连接", "loading": "正在连接…", "loaded": "已连接（首次请求时验证）",
                      "unloading": "正在断开…", "failed": "连接失败", "unload_failed": "断开失败", "switching": "正在切换…"}
            self.model_status.setText(f"API · {self.config['translation']['api']['model']} · {labels.get(state, state)}")
            self.model_status.setToolTip(self.config["translation"]["api"]["base_url"])

    def import_local_model(self, checked=False, *, builtin=False):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择本地模型", "", "GGUF 模型 (*.gguf)")
        if path:
            try:
                if builtin:
                    self.engine.request_model_import(path, builtin=True, builtin_model=self.model_management.selected_builtin())
                else:
                    self.engine.request_model_import(path)
            except ValueError as error:
                self.set_status(str(error))

    def download_builtin_model(self):
        model = self.model_management.selected_builtin()
        dialog = ModelDownloadDialog(self, self.config["translation"].get("download_source", "modelscope"), model)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            try:
                source = dialog.source.currentData()
                self.config["translation"]["download_source"] = source
                self.persist()
                directory = self.engine.root / Path(BUILTINS[model].path).parent
                self.engine.request_model_import(directory, builtin=True, download_source=source, builtin_model=model)
            except (ValueError, OSError) as error:
                self.set_status(str(error))

    def detect_builtin_model(self):
        try:
            self.engine.request_model_import(self.engine.root, builtin=True, detect=True, builtin_model=self.model_management.selected_builtin())
        except (ValueError, OSError) as error:
            self.set_status(str(error))

    def import_model_preset(self, model):
        path, _ = QFileDialog.getOpenFileName(self, "导入预设（覆盖此模型已有预设）", "", "UmaOCR 预设 (*.json)")
        if path:
            try:
                self.engine.import_model_preset(model, path)
                self.model_management.refresh()
            except (ValueError, OSError) as error:
                self.set_status(f"预设导入失败：{error}")

    def reset_settings(self):
        dialog = ResetDialog(self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.reset_scope = dialog.all_data.isChecked()
            self.close()

    def update_capacity_hint(self):
        lanes = self.local_concurrency.value()
        per_lane = self.local_context.value() / lanes
        amount = f"{per_lane:g}" if per_lane.is_integer() else f"约 {per_lane:.2f}"
        tip = ("增大总上下文会占用更多内存或显存。" if self.local_context.isEnabled()
               else "请先在主界面释放模型，再修改运行设置。")
        self.capacity_hint.setText(f"最多同时翻译 {lanes} 条，每条可用 {amount}K 上下文。{tip}")

    def local_capacity_changed(self):
        total = self.local_context.value()
        self.local_concurrency.blockSignals(True)
        self.local_concurrency.setMaximum(min(16, total))
        self.local_concurrency.blockSignals(False)
        self.config["translation"].update(local_context_k=total, local_concurrency=self.local_concurrency.value())
        self.update_capacity_hint()
        self.persist()

    def translation_device_changed(self):
        self.config["translation"]["device"] = self.translation_device.currentData()
        self.persist()
        self.model_management.update_recommendation()

    def model_label(self, model, source=""):
        if model in BUILTINS:
            return "Hy-MT2 " + BUILTINS[model].label + ("（文件缺失）" if not self.engine.model_available(model) else "（内置）")
        label = Path(source).name if source else model
        return label + ("（旧记录）" if model.startswith("umaocr-local-") else "")

    def remove_local_model(self, model):
        try:
            self.engine.request_model_remove(model)
        except ValueError as error:
            self.set_status(str(error))

    def model_changed(self):
        try:
            self.engine.select_model(self.model_choice.currentData())
            self.config["translation"]["_model_selection_explicit"] = True
            self.persist()
        except ValueError as error:
            self.set_status(str(error))

    def toggle_hidden(self):
        self.hidden = not self.hidden
        self.update_key_labels()
        self.render_subtitle()

    def toggle_lock(self):
        self.config["ui"]["locked"] = not self.config["ui"]["locked"]
        self.subtitle.apply_style()
        self.update_lock_label()
        self.persist()

    def update_lock_label(self):
        original = self.config["ui"]["display_mode"] == "original"
        self.original_style.setEnabled(original)
        self.opacity_label.setText(
            "备用底板不透明度" if original and self.original_style.currentData() == "native"
            else "背景不透明度"
        )
        if self.config["ui"]["display_mode"] == "original":
            self.font_label.setText("自动字号上限")
            self.font_size.setToolTip(
                "按识别行的字形高度自动匹配字号；优先缩小到原框内，最小 8 px。"
            )
            self.lock_button.setEnabled(False)
            self.lock_button.setText("原位置字幕穿透")
            return
        self.lock_button.setEnabled(True)
        self.font_label.setText("字号")
        self.font_size.setToolTip("固定字幕使用此字号。")
        self.lock_button.setText(
            "解锁字幕" if self.config["ui"]["locked"] else "锁定字幕"
        )

    def font_setting_key(self):
        return "original_font_px" if self.display_mode.currentData() == "original" else "font_px"

    def style_changed(self):
        self.config["ui"]["original_style"] = self.original_style.currentData()
        self.update_lock_label()
        self.config["ui"][self.font_setting_key()] = self.font_size.value()
        key = (
            "original_opacity"
            if self.config["ui"]["display_mode"] == "original"
            else "opacity"
        )
        self.config["ui"][key] = self.opacity.value()
        self.subtitle.apply_style()
        self.render_subtitle()
        self.safe_overlay()
        self.persist()

    def display_mode_changed(self):
        self.config["ui"]["display_mode"] = self.display_mode.currentData()
        self.font_size.blockSignals(True)
        self.font_size.setValue(self.config["ui"][self.font_setting_key()])
        self.font_size.blockSignals(False)
        self.opacity.blockSignals(True)
        key = (
            "original_opacity"
            if self.display_mode.currentData() == "original"
            else "opacity"
        )
        self.opacity.setValue(self.config["ui"][key])
        self.opacity.blockSignals(False)
        self.update_lock_label()
        self.render_subtitle()
        self.persist()

    def probe_finished(self):
        if not self.closing:
            self.binding.poll()
            self.render_subtitle()

    def eventFilter(self, watched, event):
        if watched is self.performance_label and event.type() == QEvent.Type.Show:
            QTimer.singleShot(0, self.refresh_visible_performance)
        if event.type() in (QEvent.Type.FocusIn, QEvent.Type.FocusOut) and hasattr(
            self, "original"
        ):
            QTimer.singleShot(0, self.render_subtitle)
        return super().eventFilter(watched, event)

    def remember_geometry(self):
        self.config["ui"]["overlay_geometry"] = list(self.subtitle.geometry().getRect())

    def persist(self):
        if self.reset_scope is not None:
            return
        try:
            with self.engine.lock:
                save_settings(self.config, self.engine.root)
        except OSError as error:
            self.set_status(f"设置保存失败：{error}")

    def translation_changed(self):
        self.reload_translation(self.translation_mode.currentData())

    def reload_terms(self):
        self.reload_translation()

    def reload_translation(self, mode=None):
        if self.dictionary_dialog.busy:
            self.set_status("词典正在处理，请稍后重载")
            self.translation_mode.blockSignals(True)
            self.translation_mode.setCurrentIndex(self.translation_mode.findData(self.engine.policy.mode))
            self.translation_mode.blockSignals(False)
            return
        self.translation_mode.setEnabled(False)

        def reload():
            try:
                self.engine.update_translation(mode)
                return ""
            except Exception as error:
                return f"术语表重载失败，保留当前有效版本：{error}"

        def done(error):
            self.translation_mode.setEnabled(True)
            self.translation_mode.blockSignals(True)
            self.translation_mode.setCurrentIndex(self.translation_mode.findData(self.engine.policy.mode))
            self.translation_mode.blockSignals(False)
            self.set_term_warning(error)
            if not error:
                self.persist()

        self.dictionary_dialog.submit(reload, done, allow_hidden=True)

    def set_term_warning(self, text):
        remaining = (
            self.warning_label.text().replace(self.term_warning, "").strip()
            if self.term_warning
            else self.warning_label.text().strip()
        )
        self.term_warning = text
        self.warning_label.setText(
            "\n".join(part for part in (remaining, text) if part)
        )
        self.warning_label.setVisible(bool(self.warning_label.text()))

    def receive(self, event):
        if self.closing:
            return
        if "metrics" in event and self.engine.current(event):
            metrics = event["metrics"]
            self.metrics_label.setText(
                f"检测 {metrics['full_detections']} · 识别 {metrics['recognition_calls']} · 翻译请求 {metrics['final_requests']}"
            )
        if event["type"] == "model_state":
            state = event["state"]
            busy = state in ("loading", "unloading", "importing", "removing", "downloading", "detecting", "switching")
            self.model_choice.setEnabled(state in ("unloaded", "failed"))
            self.translation_device.setEnabled(state in ("unloaded", "failed"))
            self.model_load.setEnabled(state in ("unloaded", "failed"))
            self.model_unload.setEnabled(state in ("loaded", "failed", "unload_failed"))
            self.model_refresh.setEnabled(not busy)
            self.model_import.setEnabled(state == "unloaded")
            self.model_cancel_import.setEnabled(state in ("importing", "downloading", "detecting"))
            self.model_cancel_import.setText("取消下载" if state == "downloading" else "取消检测" if state == "detecting" else "取消导入")
            labels = {"switching": "正在切换翻译服务…", "detecting": "正在检测…", "downloading": "正在下载…", "importing": "正在导入…", "removing": "正在移除记录…", "unloaded": "未加载", "loading": "正在加载…", "loaded": "已加载", "unloading": "正在释放…", "failed": "加载失败", "unload_failed": "释放失败，请重试"}
            model_label = "Hy-MT2 " + BUILTINS[event["model"]].label if event["model"] in BUILTINS else Path(self.engine.model_sources[event["model"]]).name if event["model"] in self.engine.model_sources else event["model"]
            self.model_status.setText(f"{model_label} · {labels[state]}" + (f"\n{event['error']}" if event["error"] else ""))
            info = event.get("info", {})
            if state == "loaded" and info:
                self.model_status.setText(self.model_status.text() + f" · {info.get('device', '')}" + ("（自动回退）" if info.get("fallback_reason") else ""))
                self.model_status.setToolTip(info.get("path", ""))
            if "models" in event:
                self.model_choice.blockSignals(True)
                self.model_choice.clear()
                for model in dict.fromkeys((event["model"], *event["models"])):
                    self.model_choice.addItem(self.model_label(model, self.engine.model_sources.get(model, "")), model)
                self.model_choice.setCurrentIndex(self.model_choice.findData(event["model"]))
                self.model_choice.blockSignals(False)
            # Import can change selection without a list response.
            if self.model_choice.findData(event["model"]) < 0:
                self.model_choice.addItem(event["model"], event["model"])
            self.model_choice.blockSignals(True)
            self.model_choice.setCurrentIndex(self.model_choice.findData(event["model"]))
            self.model_choice.blockSignals(False)
            for index in range(self.model_choice.count()):
                model = self.model_choice.itemData(index)
                self.model_choice.setItemText(index, self.model_label(model, self.engine.model_sources.get(model, "")))
            self.model_management.refresh(state)
            self.model_missing = state == "unloaded" and not self.engine.model_available()
            if self.model_missing:
                self.model_status.setText("模型文件缺失 · 请在 设置 → 翻译 选择文件或下载")
            self.update_api_controls(state)
            if self.config["translation"].get("backend") == "api" and event.get("error"):
                self.model_status.setText(self.model_status.text() + "\n" + event["error"])
            if event.get("error"):
                self.model_management.set_progress(event["error"])
            elif busy:
                self.model_management.set_progress(labels[state])
            else:
                self.model_management.set_progress("")
            if event.get("available") is False and event.get("error"):
                self.show_translation_settings()
        elif event["type"] == "api_wait":
            from .api_translation import api_identity

            if (self.config["translation"].get("backend") != "api"
                    or event["scope"] != api_identity(self.config["translation"])):
                return
            if self.engine.model_state == "loaded":
                if event["seconds"]:
                    self.model_management.api_status.setText(f"冷却 {event['seconds']} 秒")
                    self.model_management.set_progress(event["text"])
                    self.model_status.setText(f"API · {self.config['translation']['api']['model']} · {event['text']}")
                else:
                    self.model_management.api_status.setText("已连接")
                    self.model_management.set_progress("")
                    self.update_api_controls("loaded")
        elif event["type"] == "model_paths":
            for model, path in event["paths"].items():
                index = self.model_choice.findData(model)
                if index >= 0 and path:
                    self.model_choice.setItemText(index, self.model_label(model, path))
                    self.model_choice.setItemData(index, f"{path}\n{model}", Qt.ItemDataRole.ToolTipRole)
        elif event["type"] == "model_import":
            self.set_status(event["text"])
            self.model_management.set_progress(event["text"])
        elif event["type"] == "status":
            self.set_status(event["text"])
        elif event["type"] == "capture_fault":
            self.probe.results.clear()
            self.original.hide()
        elif event["type"] == "warning":
            self.hotkey_warning(event["text"])
        elif event["type"] == "filter_stats" and self.engine.current(event):
            self.filter_label.setText(
                f"有效条目 {event['effective']} 个 · 过滤 {event['filtered']} 行 · 忽略区域 {event['manual_regions']} 个"
            )
        elif event["type"] == "ocr_info" and self.engine.current(event):
            self.ocr_detail_label.setText(
                (f"{event['device']} · " if "device" in event else "")
                + f"PP-OCRv6 Small · 完整识别 {event['elapsed_ms']:.0f} ms"
                + (f"\n{event['fallback_reason']}" if event.get("fallback_reason") else "")
            )
        elif event["type"] == "rows" and self.engine.current(event):
            selected = self.table.currentRow()
            selected_token = (
                (self.rows[selected]["id"], self.rows[selected]["text_version"])
                if 0 <= selected < len(self.rows)
                else None
            )
            self.rows = event["rows"]
            selected = next(
                (
                    index
                    for index, row in enumerate(self.rows)
                    if (row["id"], row["text_version"]) == selected_token
                ),
                -1,
            )
            self.table.blockSignals(True)
            if self.table.rowCount() != len(self.rows):
                self.table.setRowCount(len(self.rows))
            changed_rows = set()
            for index, row in enumerate(self.rows):
                for column, value in enumerate(
                    (
                        row["text"],
                        row["translated"]
                        or row["error"]
                        or row.get("phase", "翻译中…"),
                        row["source"]
                        + (" · " + row["phase"] if row.get("phase") else ""),
                    )
                ):
                    item = self.table.item(index, column)
                    if item is None:
                        item = QTableWidgetItem(value)
                        self.table.setItem(index, column, item)
                        changed_rows.add(index)
                    elif item.text() != value:
                        item.setText(value)
                        changed_rows.add(index)
                    tooltip = row["error"] or row.get("review_reason", "")
                    if item.toolTip() != tooltip:
                        item.setToolTip(tooltip)
            widths = tuple(self.table.columnWidth(column) for column in range(self.table.columnCount()))
            layout_context = (widths, self.table.font().key(), self.table.devicePixelRatioF())
            if layout_context != self.table_layout_context:
                self.table.resizeRowsToContents()
                self.table_layout_context = layout_context
            else:
                for index in sorted(changed_rows):
                    self.table.resizeRowToContents(index)
            if 0 <= selected < len(self.rows):
                self.table.selectRow(selected)
            else:
                self.table.clearSelection()
                self.table.setCurrentCell(-1, -1)
                self.correction.clear()
                self.correction_baseline = ""
            self.table.blockSignals(False)
            self.update_retranslation_controls()
            if not self.rows:
                self.timing_label.setText("等待下一次识别…")
            self.render_subtitle()
            self.engine.acknowledge_performance(event["rows"])
        elif event["type"] == "timing" and self.engine.current(event):
            self.timing_label.setText(
                f"本次首条 {event['first_ms']:.0f} ms · 全部完成 {event['all_ms']:.0f} ms（从程序检测到变化计时）"
            )

    def render_subtitle(self):
        if self.closing:
            return
        permitted = not self.hidden and not self.selecting
        if self.binding.enabled:
            permitted &= not self.engine.suspended and self.engine.display_ready
            permitted &= bool(self.binding.current and self.binding.current.foreground)
        if not permitted:
            self.original.hide()
            self.subtitle.hide()
            return
        reason = ""
        original_mode = self.config["ui"]["display_mode"] == "original"
        if original_mode:
            self.subtitle.hide()
            self.subtitle.label.clear()
            if self.rows and not self.engine.region:
                reason = "尚未选择识别区域，原位置字幕未显示"
        original_visible = False
        if (
            original_mode
            and self.engine.region
            and self.rows
        ):
            dpi = self.binding.current.dpi if self.binding.current else 96
            passed, reason = self.probe.ensure(self.engine.region, dpi)
            if self.probe.busy:
                self.original.hide()
                self.subtitle.hide()
                if self.original_reason != reason:
                    self.original_reason = reason
                    self.set_status(reason)
                return
            if passed:
                try:
                    snapshot = self.engine.overlay_snapshot
                    frame = None
                    if snapshot is not None and snapshot[:3] == (
                        self.engine.session, self.engine.capture_version, self.engine.region
                    ):
                        frame = snapshot[3]
                    reason = self.original.prepare(
                        self.rows,
                        self.engine.region,
                        self.config["ui"]["original_font_px"],
                        self.config["ui"]["original_opacity"],
                        style=self.original_style.currentData(),
                        frame=frame,
                        manual_boxes=tuple(self.engine.manual_boxes),
                        dpi=dpi,
                    )
                    if self.original.placed:
                        if self.original.reveal():
                            original_visible = True
                        else:
                            reason = "覆盖层捕获排除失败，原位置字幕未显示"
                    elif not reason:
                        self.original.hide()
                        self.subtitle.hide()
                        self.show_overlay_waiting(self.rows)
                        return
                except (OSError, ValueError) as error:
                    reason = f"原位置字幕不可用：{error}"
        if not original_visible:
            self.original.hide()
        else:
            pending = [row for row in self.rows if not row["translated"] or row["source"] == "待确认"]
            if pending and not reason:
                self.show_overlay_waiting(pending)
            elif getattr(self, "overlay_wait_reason", ""):
                self.overlay_wait_reason = ""
                if not reason:
                    self.set_status("原位置字幕已更新")
        if reason != self.original_reason:
            previous_reason = self.original_reason
            self.original_reason = reason
            if reason:
                self.set_status(reason)
            elif previous_reason and original_visible and not pending:
                self.set_status("原位置字幕已更新")
        if original_mode:
            # Fixed subtitles are an explicit display mode, never an automatic
            # destination for failed original-position placement or exclusion.
            self.subtitle.hide()
            self.subtitle.label.clear()
            return
        text = "\n\n".join(
            f"{index + 1}. {self.row_caption(row)}"
            for index, row in enumerate(self.rows)
        )
        if self.subtitle.label.text() != text:
            self.subtitle.label.setText(text)
        self.subtitle.setVisible(bool(text))
        if self.subtitle.isVisible():
            self.subtitle.excluded = exclude_capture(self.subtitle)
            self.safe_overlay(force_outside=bool(reason))

    def show_overlay_waiting(self, rows):
        phases = list(dict.fromkeys(
            (row.get("phase") or "识别结果待确认") if row["source"] == "待确认" else "翻译失败，请刷新或重连" if row["source"] == "失败"
            else (row.get("phase") or "等待翻译")
            for row in rows))
        waiting = "原位置字幕等待可用译文：" + "、".join(phases)
        if getattr(self, "overlay_wait_reason", "") != waiting:
            self.overlay_wait_reason = waiting
            self.set_status(waiting)

    @staticmethod
    def row_caption(row):
        if row["source"] == "术语待核对":
            return "[术语待核对] " + row["translated"]
        return row["translated"] or (
            "[待确认] " + row["text"]
            if row["source"] == "待确认"
            else "[翻译失败]"
            if row["error"]
            else "[" + row.get("phase", "翻译中…") + "]"
        )

    def row_selected(self):
        index = self.table.currentRow()
        if 0 <= index < len(self.rows):
            self.correction.setText(self.rows[index]["translated"])
            self.correction_baseline = self.correction.text()
            self.correction_edit_revision = self.rows[index].get("correction_revision", 0)
        self.update_retranslation_controls()

    @staticmethod
    def exclude_comparison(dialog):
        return exclude_capture(dialog)

    def update_retranslation_controls(self):
        index = self.table.currentRow()
        selected = self.rows[index] if 0 <= index < len(self.rows) else None
        reason, record = "请先选择条目", {}
        if selected:
            with self.engine.lock:
                row = next((row for row in self.engine.rows if
                            (row["id"], row["text_version"]) == (selected["id"], selected["text_version"])), None)
                if row is not None:
                    reason = self.engine.retranslation_reason(row)
                    record = dict(self.engine.retranslations.get((row["id"], row["text_version"]), {}))
                else:
                    reason = "条目已变化，请重新选择"
        self.retranslate_button.setEnabled(not self.closing and not reason)
        self.retranslate_button.setToolTip(reason or "重新请求当前翻译服务；成功后自动更新模型译文")
        self.compare_button.setEnabled(selected is not None and not self.closing)
        self.retranslation_status.setText(record.get("status", ""))
        if self.comparison_dialog:
            self.comparison_dialog.refresh()

    def retranslate_selected(self):
        index = self.table.currentRow()
        if not 0 <= index < len(self.rows):
            self.set_status("请先选择要重译的条目")
            return
        row = self.rows[index]
        try:
            self.engine.request_retranslation(row["id"], row["text_version"])
        except Exception as error:
            self.set_status(f"无法重译：{error}")
        self.update_retranslation_controls()

    def open_comparison(self):
        index = self.table.currentRow()
        if not 0 <= index < len(self.rows):
            return
        if self.comparison_dialog:
            self.comparison_dialog.close()
            self.comparison_dialog.deleteLater()
        self.comparison_dialog = RetranslationDialog(self, self.rows[index])
        self.comparison_dialog.show()
        self.guard_exclusion()

    def fill_retranslation(self, dialog):
        row = dialog.current_row()
        if row is None or not dialog.fill.isEnabled():
            dialog.refresh()
            return
        if self.correction.text() != self.correction_baseline:
            if QMessageBox.question(self, "替换未保存的修正", "修正框中有未保存的内容，是否用重译候选替换？") != QMessageBox.StandardButton.Yes:
                return
        row = dialog.current_row()
        if row is None:
            dialog.refresh()
            return
        with self.engine.lock:
            record = self.engine.retranslations.get(dialog.token, {})
            if (record.get("busy", True)
                    or record.get("new_translation") != dialog.candidate.toPlainText()):
                dialog.refresh()
                return
        # Resolve again after the confirmation's nested event loop.
        index = next((index for index, value in enumerate(self.rows)
                      if (value["id"], value["text_version"]) == dialog.token), None)
        if index is None:
            return
        self.table.selectRow(index)
        self.correction_edit_revision = row.get("correction_revision", 0)
        self.correction_baseline = row["translated"]
        self.correction.setText(dialog.candidate.toPlainText())
        self.records_button.setChecked(True)
        self.correction.setFocus()

    def open_corrections(self):
        index = self.table.currentRow()
        self.correction_dialog.open(self.rows[index]["text"] if 0 <= index < len(self.rows) else "")

    def save_correction(self):
        index = self.table.currentRow()
        if not 0 <= index < len(self.rows):
            self.set_status("请先选择要修正的条目")
            return
        try:
            row = self.rows[index]
            self.engine.correct(
                row["text"],
                self.correction.text(),
                item_id=row["id"],
                text_version=row["text_version"],
                expected_revision=self.correction_edit_revision,
            )
            self.correction_edit_revision = self.engine.cache.correction(row["text"])["revision"]
            self.correction_baseline = self.correction.text()
            self.set_status("人工修正已保存，优先于模型译文")
        except Exception as error:
            self.set_status(f"修正保存失败：{error}")

    def display_changed(self, *args):
        self.screens.clear()
        for screen in QApplication.screens():
            self.screens.addItem(screen.name(), native_screen_name(screen))
        if self.binding.enabled:
            self.original.hide()
            self.probe.results.clear()
            self.engine.suspend_capture(True)
            self.binding.poll()
            return
        self.resume_after_selection = False
        if self.selector and self.selector.isVisible():
            self.selector.reject()
        self.engine.clear_region()
        self.config["region"] = None
        self.persist()
        self.set_status("显示器或 DPI 已变化，已暂停，请重新框选区域")

    def closeEvent(self, event):
        if self.shutdown_complete:
            event.accept()
            return
        event.ignore()
        if self.closing:
            return
        self.closing = True
        if self.reset_scope is not None:
            self.engine.stop.set()
            self.engine.cancel_model_import()
        self.guard.stop()
        self.settings_dialog.close()
        if self.comparison_dialog:
            self.comparison_dialog.close()
        if self.api_dialog:
            self.api_dialog.reject()
        self.dictionary_dialog.dispose()
        self.correction_dialog.dispose()
        self.restore_settings_after_selection = False
        self.resume_after_selection = False
        self.hotkeys.close()
        if self.reset_scope is None:
            self.remember_geometry()
            self.persist()
        if self.selector:
            self.selector.close()
        self.subtitle.close()
        self.original.close()
        self.probe.close()
        self.setEnabled(False)
        self.set_status("正在关闭项目翻译进程…" if self.engine.service_used else "正在停止识别并退出…")

        def shutdown():
            try:
                self.model_management.stop_workers()
                self.dictionary_dialog.stop_workers()
                self.correction_dialog.stop_workers()
                if self.api_dialog and self.api_dialog.worker:
                    self.api_dialog.worker.join(self.config["app"]["request_timeout_seconds"] + 1)
                report = self.engine.shutdown(stop_service=True)
                if self.api_dialog and self.api_dialog.worker and self.api_dialog.worker.is_alive():
                    report.setdefault("errors", []).append("API 连接测试尚未停止")
                if self.reset_scope is not None:
                    if report.get("errors") or not report.get("worker_threads_stopped"):
                        report.setdefault("errors", []).append("资源清理未完成，未执行重置")
                    else:
                        from .reset import reset_user_data

                        reset_user_data(self.engine.root, all_data=self.reset_scope)
                        report["reset_complete"] = True
            except Exception as error:
                LOG.exception("Application shutdown failed")
                report = {"errors": [str(error)]}
            self.shutdown_finished.emit(report)

        self.shutdown_thread = threading.Thread(target=shutdown, daemon=True)
        self.shutdown_thread.start()

    def finish_shutdown(self, report):
        self.shutdown_report = report
        if self.reset_scope is not None and not report.get("reset_complete"):
            self.set_status("重置失败，未报告成功；请关闭程序后检查日志并重试")
            QMessageBox.critical(self, "重置未完成", "\n".join(report.get("errors", ["未知清理错误"])) + "\n程序保持停止状态，可关闭退出。")
            self.shutdown_complete = True
            self.setEnabled(True)
            self.centralWidget().setEnabled(False)
            return
        self.shutdown_complete = True
        if report.get("errors"):
            QMessageBox.warning(
                self,
                "退出清理未完全成功",
                "\n".join(report["errors"])
                + "\n详细记录见 logs/application.log 和 logs/shutdown-latest.json",
            )
        self.close()
