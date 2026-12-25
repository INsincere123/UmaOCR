"""API configuration; only an explicit test button sends a sample request."""

import threading

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from .api_limits import DEFAULT_ADVANCED, validate_advanced
from .api_translation import DEFAULT_API, ApiAdapter, ApiError, read_key, validate_api


class ApiConfigDialog(QDialog):
    tested = Signal(str)

    def __init__(self, panel):
        super().__init__(panel)
        self.panel = panel
        self.setWindowTitle("API 翻译配置")
        self.setMinimumWidth(560)
        self.resize(560, 260)
        self.worker = None
        self.adapter = None
        self.tested.connect(self.test_finished)
        layout = QVBoxLayout(self)
        form = QFormLayout()
        api = panel.config["translation"].get("api", DEFAULT_API)
        self.base_url = QLineEdit(api["base_url"])
        self.model = QLineEdit(api["model"])
        self.key = QLineEdit()
        self.key.setEchoMode(QLineEdit.EchoMode.Password)
        form.addRow("API 地址", self.base_url)
        form.addRow("模型名", self.model)
        form.addRow("API 密钥", self.key)
        layout.addLayout(form)
        self.advanced_toggle = QToolButton()
        self.advanced_toggle.setText("高级选项")
        self.advanced_toggle.setCheckable(True)
        self.advanced_toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.advanced_toggle.setArrowType(Qt.ArrowType.RightArrow)
        layout.addWidget(self.advanced_toggle)
        self.advanced_panel = QWidget()
        advanced_form = QFormLayout(self.advanced_panel)
        advanced_form.setContentsMargins(0, 0, 0, 0)
        advanced = panel.config["translation"].get("api_advanced", DEFAULT_ADVANCED)
        self.concurrency = QSpinBox()
        self.concurrency.setRange(1, 16)
        self.concurrency.setValue(advanced["concurrency"])
        self.request_interval = QDoubleSpinBox()
        self.request_interval.setRange(0, 60)
        self.request_interval.setDecimals(2)
        self.request_interval.setSingleStep(0.1)
        self.request_interval.setSuffix(" 秒")
        self.request_interval.setValue(advanced["request_interval_seconds"])
        self.batch_enabled = QCheckBox("试验小批量翻译")
        self.batch_enabled.setChecked(advanced.get("batch_enabled", True))
        advanced_form.addRow(self.batch_enabled)
        batch_hint = QLabel("同屏短文本合并请求，格式异常时可能增加单句补请求。手动重译仍单独请求。")
        batch_hint.setWordWrap(True)
        advanced_form.addRow(batch_hint)
        advanced_form.addRow("并发数", self.concurrency)
        advanced_form.addRow("请求间隔", self.request_interval)
        hint = QLabel("间隔按整个 API 队列两次请求的开始时间计算，0 表示不额外等待。限流时仍会整队冷却。")
        hint.setWordWrap(True)
        advanced_form.addRow(hint)
        layout.addWidget(self.advanced_panel)
        self.advanced_panel.hide()
        self.advanced_toggle.toggled.connect(self.toggle_advanced)
        self.message = QLabel("密钥加密保存在本机当前 Windows 用户下。测试连接会发送固定短句“こんにちは”。")
        self.message.setWordWrap(True)
        self.message.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.message)
        try:
            self.key.setText(read_key(panel.engine.root))
        except (OSError, ValueError):
            self.message.setText("已保存密钥无法读取，请重新填写。")
        buttons = QHBoxLayout()
        layout.addLayout(buttons)
        self.test = QPushButton("测试连接")
        self.test.clicked.connect(self.test_connection)
        self.save = QPushButton("保存")
        self.save.clicked.connect(self.validate_and_accept)
        cancel = QPushButton("取消")
        cancel.clicked.connect(self.reject)
        for button in (self.test, self.save, cancel):
            buttons.addWidget(button)

    def values(self):
        api = validate_api({"base_url": self.base_url.text(), "model": self.model.text()})
        key = self.key.text().strip()
        if not key or not key.isascii() or any(char.isspace() for char in key):
            raise ValueError("请填写有效的 API 密钥")
        return api, key

    def advanced_values(self):
        return validate_advanced({"concurrency": self.concurrency.value(),
                                  "request_interval_seconds": self.request_interval.value(),
                                  "batch_enabled": self.batch_enabled.isChecked()})

    def toggle_advanced(self, expanded):
        self.advanced_panel.setVisible(expanded)
        self.advanced_toggle.setArrowType(Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow)
        self.adjustSize()

    def validate_and_accept(self):
        try:
            self.values()
        except ValueError as error:
            self.message.setText(str(error))
            return
        self.accept()

    def test_connection(self):
        if self.worker and self.worker.is_alive():
            return
        try:
            api, key = self.values()
        except ValueError as error:
            self.message.setText(str(error))
            return
        settings = {**self.panel.config["translation"], "backend": "api", "api": api}
        self.adapter = ApiAdapter(settings, timeout=self.panel.config["app"]["request_timeout_seconds"],
                                  key=key, limiter=self.panel.engine.api_limiter)
        adapter = self.adapter
        self.test.setEnabled(False)
        self.save.setEnabled(False)
        for widget in (self.base_url, self.model, self.key, self.concurrency, self.request_interval, self.batch_enabled):
            widget.setEnabled(False)
        self.message.setText("正在测试连接…")

        def run():
            try:
                adapter.connect()
                adapter.translate("こんにちは")
                message = "连接成功，已收到有效译文。"
            except Exception as error:
                # Adapter errors are safe; unexpected exceptions may contain credentials.
                message = str(error) if isinstance(error, ApiError) else "API 连接测试失败，请检查配置。"
            finally:
                adapter.close()
            self.tested.emit(message)

        self.worker = threading.Thread(target=run, daemon=True, name="api-connection-test")
        self.worker.start()

    def test_finished(self, message):
        self.message.setText(message)
        self.test.setEnabled(True)
        self.save.setEnabled(True)
        for widget in (self.base_url, self.model, self.key, self.concurrency, self.request_interval, self.batch_enabled):
            widget.setEnabled(True)

    def stop_test(self):
        if self.adapter:
            self.adapter.cancel_startup()

    def reject(self):
        self.stop_test()
        super().reject()

    def showEvent(self, event):
        super().showEvent(event)
        self.panel.settings_dialog.exclude_capture(self)
