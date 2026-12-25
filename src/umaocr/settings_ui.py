"""Non-modal settings surface; controls remain owned by the control panel logic."""

from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtGui import QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QLabel,
    QLineEdit,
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
        for name in ("翻译", "字幕", "诊断", "快捷键"):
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


class HotkeyEdit(QLineEdit):
    recorded = Signal(str)

    def __init__(self, value):
        super().__init__(value)
        self.setReadOnly(True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.value = value

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.setFocus(Qt.FocusReason.MouseFocusReason)
        event.accept()

    def contextMenuEvent(self, event):
        event.accept()

    def focusInEvent(self, event):
        super().focusInEvent(event)
        self.setText("请按快捷键…")
        QApplication.instance().installEventFilter(self)

    def eventFilter(self, watched, event):
        if event.type() in (QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonDblClick):
            self.clearFocus()
            return True
        return False

    def focusOutEvent(self, event):
        QApplication.instance().removeEventFilter(self)
        self.setText(self.value)
        super().focusOutEvent(event)

    def finish(self, value):
        self.clearFocus()
        self.recorded.emit(value)

    def keyPressEvent(self, event):
        event.accept()
        if event.isAutoRepeat():
            return
        if event.key() == Qt.Key.Key_Escape:
            self.clearFocus()
            return
        if event.key() in (Qt.Key.Key_Control, Qt.Key.Key_Shift, Qt.Key.Key_Alt, Qt.Key.Key_Meta):
            return
        sequence = QKeySequence(event.keyCombination())
        self.finish(sequence.toString(QKeySequence.SequenceFormat.PortableText))
