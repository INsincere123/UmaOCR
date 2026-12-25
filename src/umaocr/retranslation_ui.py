"""On-demand, page-local comparison; all model work stays in Engine."""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
)


class RetranslationDialog(QDialog):
    def __init__(self, panel, row):
        super().__init__(panel)
        self.panel = panel
        self.token = (row["id"], row["text_version"])
        engine = panel.engine
        with engine.lock:
            self.session = engine.session
            self.page = engine.page_generation
            self.policy = engine.policy_generation
            current = next((item for item in engine.rows if (item["id"], item["text_version"]) == self.token), row)
            self.context = engine._row_context(current)
        self.excluded = False
        self.setWindowTitle("译文对照")
        self.setWindowModality(Qt.WindowModality.NonModal)
        self.resize(620, 540)
        layout = QVBoxLayout(self)
        self.source = self.text_box(layout, "原文")
        self.previous_label = QLabel("重译前译文")
        self.previous_label.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.previous_label)
        self.previous = QPlainTextEdit()
        self.previous.setReadOnly(True)
        layout.addWidget(self.previous)
        self.candidate = self.text_box(layout, "最新重译结果")
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.status)
        buttons = QHBoxLayout()
        self.fill = QPushButton("填入人工修正")
        self.fill.clicked.connect(lambda: panel.fill_retranslation(self))
        buttons.addWidget(self.fill)
        close = QPushButton("关闭")
        close.clicked.connect(self.close)
        buttons.addWidget(close)
        layout.addLayout(buttons)
        self.source.setPlainText(row["text"])
        self.previous.setPlainText(row["translated"])
        self.refresh()

    @staticmethod
    def text_box(layout, title):
        layout.addWidget(QLabel(title))
        box = QPlainTextEdit()
        box.setReadOnly(True)
        layout.addWidget(box)
        return box

    def current_row(self):
        engine = self.panel.engine
        with engine.lock:
            if (self.panel.closing or engine.stop.is_set() or self.session != engine.session
                    or self.page != engine.page_generation or self.policy != engine.policy_generation
                    or not engine._context_current(self.source.toPlainText(), self.context)):
                return None
            return next((dict(row) for row in engine.rows
                         if (row["id"], row["text_version"]) == self.token), None)

    def refresh(self):
        row = self.current_row()
        if row is None:
            self.fill.setEnabled(False)
            self.status.setText("条目已失效，请关闭后重新选择；此对照不可再提交。")
            return
        with self.panel.engine.lock:
            record = dict(self.panel.engine.retranslations.get(self.token, {}))
        if record:
            if self.previous.toPlainText() != record["old_translation"]:
                self.previous.setPlainText(record["old_translation"])
            self.previous_label.setText("重译前译文 · " + record["old_source"])
            if self.candidate.toPlainText() != record["new_translation"]:
                self.candidate.setPlainText(record["new_translation"])
            self.status.setText(record["status"])
        else:
            self.status.setText("尚未重译；请在主表选择本句后点击“重译选中句”。")
        self.fill.setEnabled(bool(record.get("new_translation")) and not record.get("busy", False))

    def showEvent(self, event):
        super().showEvent(event)
        self.excluded = self.panel.exclude_comparison(self)
