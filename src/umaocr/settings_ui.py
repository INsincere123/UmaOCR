"""Non-modal settings surface; controls remain owned by the control panel logic."""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QLabel,
    QPushButton,
    QScrollArea,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)


class SettingsDialog(QDialog):
    def __init__(self, parent, exclude_capture):
        super().__init__(parent)
        self.setWindowTitle("UmaOCR · 设置")
        self.setModal(False)
        self.resize(620, 500)
        self.exclude_capture = exclude_capture
        self.excluded = False
        layout = QVBoxLayout(self)
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs)
        self.pages = {}
        for name in ("翻译", "字幕", "诊断"):
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
            content = QWidget()
            page = QVBoxLayout(content)
            page.setAlignment(Qt.AlignmentFlag.AlignTop)
            scroll.setWidget(content)
            self.tabs.addTab(scroll, name)
            self.pages[name] = page
        hint = QLabel("修改立即生效并保存。")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        close_button = QPushButton("关闭")
        close_button.clicked.connect(self.hide)
        layout.addWidget(close_button, alignment=Qt.AlignmentFlag.AlignRight)

    def showEvent(self, event):
        super().showEvent(event)
        self.excluded = self.exclude_capture(self)

    def reject(self):
        # Esc hides the persistent dialog without rolling back saved changes.
        self.hide()
