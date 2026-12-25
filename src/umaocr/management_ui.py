"""Non-modal local dictionary and correction management, with serialized background I/O."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from urllib.parse import unquote

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)


def button(layout, text, callback):
    widget = QPushButton(text)
    widget.clicked.connect(callback)
    layout.addWidget(widget)
    return widget


def table(headers):
    widget = QTableWidget(0, len(headers))
    widget.setHorizontalHeaderLabels(headers)
    widget.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
    widget.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
    widget.horizontalHeader().setStretchLastSection(True)
    widths = [250, 220, 100] if len(headers) == 4 else [150, 80, 180, 180]
    for index, width in enumerate(widths):
        widget.setColumnWidth(index, width)
    return widget


def local_time(value):
    try:
        return datetime.fromisoformat(value).replace(tzinfo=timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S")
    except (ValueError, TypeError):
        return value


def fill(widget, rows):
    widget.blockSignals(True)
    widget.setRowCount(len(rows))
    for index, values in enumerate(rows):
        for column, value in enumerate(values):
            item = QTableWidgetItem(str(value))
            item.setToolTip(str(value))
            widget.setItem(index, column, item)
    widget.setCurrentCell(-1, -1)
    widget.blockSignals(False)
    widget.resizeRowsToContents()


class Results(QObject):
    ready = Signal(int, object, str)


class ManagedDialog(QDialog):
    def __init__(self, parent, title, exclude_capture):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setModal(False)
        self.resize(860, 660)
        self.excluded = False
        self.exclude_capture = exclude_capture
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="dictionary-ui")
        self.results = Results(self)
        self.results.ready.connect(self.operation_finished)
        self.ticket = 0
        self.callback = None
        self.disposed = False
        self.busy = False
        self.allow_hidden = False
        self.message = QLabel()
        self.message.setWordWrap(True)
        self.message.setTextFormat(Qt.TextFormat.PlainText)

    def submit(self, operation, callback, *, allow_hidden=False):
        if self.busy or self.disposed:
            return
        self.busy = True
        self.setEnabled(False)
        self.ticket += 1
        ticket = self.ticket
        self.callback = callback
        self.allow_hidden = allow_hidden
        self.message.setText("正在处理…")

        def run():
            try:
                value, error = operation(), ""
            except Exception as failure:
                value, error = None, str(failure)
            self.results.ready.emit(ticket, value, error)

        self.executor.submit(run)

    def operation_finished(self, ticket, value, error):
        if self.disposed:
            return
        self.busy = False
        self.setEnabled(True)
        callback, self.callback = self.callback, None
        if ticket != self.ticket and not self.allow_hidden:
            if self.isVisible():
                self.refresh_visible()
            return
        if not self.isVisible() and not self.allow_hidden:
            return
        self.message.setText(error)
        if error and hasattr(self, "pages"):
            page = self.pages[self.tabs.currentIndex()]
            for field, widget in (("zh", page.zh), ("category", page.category),
                                  ("alias", page.aliases), ("别名", page.aliases),
                                  ("ja", page.ja), ("日文", page.ja)):
                if field in error:
                    widget.setFocus()
                    break
        if not error and callback:
            callback(value)

    def showEvent(self, event):
        super().showEvent(event)
        self.excluded = self.exclude_capture(self)

    def refresh_visible(self):
        pass

    def stop_workers(self):
        # Called by the application's shutdown thread, before closing the DB.
        self.executor.shutdown(wait=True, cancel_futures=True)

    def dispose(self):
        self.disposed = True
        self.ticket += 1
        self.hide()

    def closeEvent(self, event):
        self.ticket += 1
        self.hide()
        event.accept()


class DictionaryPage(QWidget):
    def __init__(self, dialog, kind):
        super().__init__()
        self.dialog, self.kind = dialog, kind
        self.rows = []
        self.visible_rows = []
        self.revision = None
        self.selected_key = None
        self.baseline = None
        layout = QVBoxLayout(self)
        filters = QHBoxLayout()
        self.search = QLineEdit()
        self.search.setPlaceholderText("搜索日文、中文或别名")
        filters.addWidget(self.search, 1)
        self.origin = QComboBox()
        self.origin.addItems(["全部来源", "内置", "个人覆盖", "个人新增"])
        filters.addWidget(self.origin)
        self.enabled = QComboBox()
        self.enabled.addItems(["全部状态", "已启用", "已禁用"])
        filters.addWidget(self.enabled)
        button(filters, "刷新", self.refresh)
        layout.addLayout(filters)
        self.table = table(["日文", "中文", "来源", "状态"])
        layout.addWidget(self.table, 1)
        self.source = QLabel()
        self.source.setWordWrap(True)
        self.source.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.source.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.source)
        form = QFormLayout()
        self.ja, self.zh = QLineEdit(), QLineEdit()
        form.addRow("日文", self.ja)
        form.addRow("中文", self.zh)
        self.category, self.aliases = QLineEdit(), QLineEdit()
        self.match = QComboBox()
        self.match.addItem("句中匹配主词条", "substring")
        self.match.addItem("仅整句匹配", "exact")
        if kind == "terms":
            self.aliases.setPlaceholderText("多个别名用 | 分隔；别名仅整句匹配")
            form.addRow("类别", self.category)
            form.addRow("别名", self.aliases)
            form.addRow("匹配方式", self.match)
        layout.addLayout(form)
        actions = QHBoxLayout()
        button(actions, "新增", self.new)
        self.save_button = button(actions, "保存", self.save)
        self.delete_button = button(actions, "禁用／删除", lambda: self.action("delete"))
        self.restore_button = button(actions, "恢复默认／移除覆盖", lambda: self.action("restore"))
        layout.addLayout(actions)
        self.save_button.setEnabled(dialog.engine.cache is not None)
        self.delete_button.setEnabled(dialog.engine.cache is not None)
        self.restore_button.setEnabled(dialog.engine.cache is not None)
        self.table.itemSelectionChanged.connect(self.select)
        self.search.textChanged.connect(self.filter)
        self.origin.currentIndexChanged.connect(self.filter)
        self.enabled.currentIndexChanged.connect(self.filter)
        self.reset_editor()

    def values(self):
        return (self.ja.text(), self.zh.text(), self.category.text(),
                self.aliases.text(), self.match.currentData())

    def dirty(self):
        return self.baseline is not None and self.values() != self.baseline

    def discard(self):
        if not self.dirty():
            return True
        return QMessageBox.question(self, "未保存的编辑", "放弃当前未保存的修改？",
                                    QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel,
                                    QMessageBox.StandardButton.Cancel) == QMessageBox.StandardButton.Discard

    def reset_editor(self, row=None):
        row = row or {}
        self.selected_key = row.get("ja")
        self.ja.setText(row.get("ja", ""))
        self.zh.setText(row.get("zh", ""))
        self.category.setText(row.get("category", "个人术语"))
        self.aliases.setText(" | ".join(row.get("aliases", [])))
        self.match.setCurrentIndex(self.match.findData(row.get("match", "substring")))
        sources = row.get("source", "个人设置")
        if isinstance(sources, list):
            sources = "\n".join(unquote(source.get("url", source.get("review", ""))) for source in sources)
        self.source.setText(("内置来源：" if row.get("builtin") else "来源：") + sources)
        self.source.setToolTip(sources)
        self.baseline = self.values()

    def new(self):
        if self.discard():
            self.table.blockSignals(True)
            self.table.clearSelection()
            self.table.setCurrentCell(-1, -1)
            self.table.blockSignals(False)
            self.reset_editor()

    def select(self):
        index = self.table.currentRow()
        if 0 <= index < len(self.visible_rows):
            if self.discard():
                self.reset_editor(self.visible_rows[index])
            else:
                self.table.blockSignals(True)
                old = next((i for i, row in enumerate(self.visible_rows) if row["ja"] == self.selected_key), -1)
                self.table.setCurrentCell(old, 0)
                self.table.blockSignals(False)

    def filter(self):
        query, origin, enabled = self.search.text().casefold(), self.origin.currentText(), self.enabled.currentIndex()
        self.visible_rows = [row for row in self.rows if
                             (not query or query in " ".join([row["ja"], row["zh"], *row.get("aliases", [])]).casefold())
                             and (origin == "全部来源" or row["origin"] == origin)
                             and (enabled == 0 or row["enabled"] == (enabled == 1))]
        fill(self.table, [(row["ja"], row["zh"], row["origin"], "已启用" if row["enabled"] else "已禁用")
                          for row in self.visible_rows])

    def refresh(self):
        if self.discard():
            self.dialog.submit(lambda: self.dialog.engine.dictionaries.listing(self.kind), self.loaded)

    def loaded(self, value):
        self.rows, self.revision = value["rows"], value["revision"]
        self.reset_editor()
        self.filter()
        if self.dialog.engine.cache is None:
            self.dialog.message.setText("缓存不可写，词典仅可查看；无法保存复核状态。")

    def save(self):
        entry = {"ja": self.ja.text(), "zh": self.zh.text()}
        if self.kind == "terms":
            entry.update(category=self.category.text(), aliases=[value.strip() for value in self.aliases.text().split("|") if value.strip()],
                         match=self.match.currentData())
        self.action("save", entry)

    def action(self, action, entry=None):
        if self.dialog.busy or self.revision is None:
            return
        if action != "save" and not self.selected_key:
            self.dialog.message.setText("请先选择词条")
            return
        if action != "save" and not self.discard():
            return
        engine, kind, key, revision = self.dialog.engine, self.kind, self.selected_key, self.revision
        self.dialog.submit(lambda: engine.edit_dictionary(kind, action, key, entry, revision), self.saved)

    def saved(self, changed):
        self.baseline = self.values()
        self.dialog.changed.emit()
        self.dialog.submit(lambda: self.dialog.engine.dictionaries.listing(self.kind), self.loaded)


class DictionaryDialog(ManagedDialog):
    changed = Signal()

    def __init__(self, parent, engine, exclude_capture):
        super().__init__(parent, "UmaOCR · 词典管理", exclude_capture)
        self.engine = engine
        layout = QVBoxLayout(self)
        hint = QLabel("保存后立即生效，仅更新受影响的译文。人工译文优先于菜单整句，菜单整句优先于游戏术语。内置词典保留，修改保存为个人设置。")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        self.tabs = QTabWidget()
        self.pages = [DictionaryPage(self, kind) for kind in ("terms", "menu")]
        for page, name in zip(self.pages, ("游戏术语", "菜单整句")):
            self.tabs.addTab(page, name)
        layout.addWidget(self.tabs)
        layout.addWidget(self.message)
        self.tabs.currentChanged.connect(lambda index: self.pages[index].refresh() if self.pages[index].revision is None else None)

    def open(self):
        self.show()
        self.raise_()
        self.activateWindow()
        self.pages[self.tabs.currentIndex()].refresh()

    def refresh_visible(self):
        self.pages[self.tabs.currentIndex()].refresh()

    def reject(self):
        self.close()

    def closeEvent(self, event):
        if any(page.dirty() for page in self.pages) and not self.disposed:
            if not all(page.discard() for page in self.pages):
                event.ignore()
                return
            for page in self.pages:
                page.reset_editor()
        super().closeEvent(event)


class CorrectionDialog(ManagedDialog):
    def __init__(self, parent, engine, exclude_capture):
        super().__init__(parent, "UmaOCR · 人工修正记录", exclude_capture)
        self.engine = engine
        self.rows, self.history = [], []
        self.offset = self.history_offset = 0
        self.current = None
        layout = QVBoxLayout(self)
        filters = QHBoxLayout()
        self.search = QLineEdit()
        self.search.setPlaceholderText("搜索原文或当前人工译文")
        filters.addWidget(self.search, 1)
        self.review = QCheckBox("仅待复核")
        filters.addWidget(self.review)
        button(filters, "搜索／刷新", self.refresh)
        layout.addLayout(filters)
        self.table = table(["原文", "当前译文", "状态", "修改时间"])
        layout.addWidget(self.table, 1)
        pagination = QHBoxLayout()
        button(pagination, "上一页", lambda: self.page(-1))
        button(pagination, "下一页", lambda: self.page(1))
        layout.addLayout(pagination)
        self.detail = QLabel("选择条目查看历史；待复核人工译文继续优先显示。")
        self.detail.setWordWrap(True)
        self.detail.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.detail)
        self.editor = QLineEdit()
        layout.addWidget(self.editor)
        actions = QHBoxLayout()
        button(actions, "保存修改并确认", self.save)
        button(actions, "确认无误", self.confirm)
        button(actions, "恢复所选历史版本", self.restore)
        layout.addLayout(actions)
        self.timeline = table(["时间", "操作", "原译文", "新译文", "原因"])
        layout.addWidget(self.timeline, 1)
        history_buttons = QHBoxLayout()
        button(history_buttons, "更近历史", lambda: self.history_page(-1))
        button(history_buttons, "更早历史", lambda: self.history_page(1))
        layout.addLayout(history_buttons)
        layout.addWidget(self.message)
        self.table.itemSelectionChanged.connect(self.select)
        self.search.returnPressed.connect(self.refresh)
        self.review.toggled.connect(self.refresh)

    def open(self, text=""):
        self.show()
        self.raise_()
        self.activateWindow()
        self.search.setText(text)
        self.refresh()

    def refresh(self):
        self.load_page(0)

    def refresh_visible(self):
        self.refresh()

    def page(self, direction):
        self.load_page(max(0, self.offset + direction * 50))

    def load_page(self, offset):
        if self.busy:
            return
        if self.engine.cache is None:
            self.message.setText("缓存不可用，无法查看或保存人工修正记录")
            return
        cache, query, review = self.engine.cache, self.search.text(), self.review.isChecked()

        def loaded(rows):
            self.offset = offset
            self.rows = rows
            self.current = None
            self.editor.clear()
            fill(self.timeline, [])
            fill(self.table, [(row["original"], row["translated"], "待复核" if row["needs_review"] else "已确认", local_time(row["updated"]))
                              for row in rows])
            self.message.setText(f"第 {offset // 50 + 1} 页 · {len(rows)} 条")

        self.submit(lambda: cache.corrections_page(query, review, offset), loaded)

    def select(self):
        if self.busy:
            return
        index = self.table.currentRow()
        if 0 <= index < len(self.rows):
            self.current = dict(self.rows[index])
            self.editor.setText(self.current["translated"])
            self.detail.setText(self.current["original"] + "\n" + self.current["reason"])
            self.history_offset = 0
            self.load_history()

    def history_page(self, direction):
        if not self.busy:
            self.history_offset = max(0, self.history_offset + direction * 50)
            self.load_history()

    def load_history(self):
        if self.current:
            cache, text, offset = self.engine.cache, self.current["original"], self.history_offset

            def loaded(rows):
                self.history = rows
                fill(self.timeline, [(local_time(row["created"]), row["action"], row["before_text"] or "", row["translated"], row["reason"]) for row in rows])
                self.message.setText(f"历史第 {offset // 50 + 1} 页 · {len(rows)} 条")

            self.submit(lambda: cache.history_page(text, offset), loaded)

    def save(self):
        if self.current:
            engine, row, value = self.engine, dict(self.current), self.editor.text()
            self.submit(lambda: engine.correct(row["original"], value, expected_revision=row["revision"]), lambda _: self.refresh())

    def confirm(self):
        if self.current:
            engine, row = self.engine, dict(self.current)
            self.submit(lambda: engine.review_correction(row["original"], row["revision"]), lambda _: self.refresh())

    def restore(self):
        index = self.timeline.currentRow()
        if self.current and 0 <= index < len(self.history):
            engine, row, history_id = self.engine, dict(self.current), self.history[index]["id"]
            self.submit(lambda: engine.review_correction(row["original"], row["revision"], history_id), lambda _: self.refresh())

    def reject(self):
        self.close()
