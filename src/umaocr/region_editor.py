"""Screenshot-style main ROI editor. No divider search runs during gameplay."""

import logging
import threading

from PySide6.QtCore import QPoint, QRect, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QRegion
from PySide6.QtWidgets import QDialog, QFrame, QPushButton

from .capture import DxCapture, monitor_for_window
from .core import Region
from .landscape import locate_divider
from .window_capture import WgcCapture
from .windows import exclude_capture

LOG = logging.getLogger(__name__)
BLUE = QColor("#0874e8")


def capture_preview(area, snapshot, stop, ready):
    """Take one owned RGB snapshot and release the capture off the UI thread."""
    try:
        capture = WgcCapture(area, snapshot) if snapshot else DxCapture(area)
        try:
            while not stop.is_set():
                frame = capture.grab()
                if frame is not None:
                    ready(frame)
                    return
                stop.wait(0.03)
        finally:
            capture.close()
    except Exception:
        LOG.exception("框选预览不可用")
        if not stop.is_set():
            ready(None)


class ActionButton(QPushButton):
    def __init__(self, parent, confirm):
        super().__init__(parent)
        self.confirm = confirm
        label = "确认选区" if confirm else "取消框选"
        self.setAccessibleName(label)
        self.setToolTip(label)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAutoDefault(False)
        self.setGeometry(47 if confirm else 3, 3, 42, 36)
        self.setStyleSheet(
            "QPushButton {border:0; border-radius:6px; background:transparent;}"
            "QPushButton:hover {background:#494949;}"
        )

    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor("#24da93" if self.confirm else "#ff634c"), 2))
        if self.confirm:
            painter.drawLine(11, 18, 18, 25)
            painter.drawLine(18, 25, 32, 11)
        else:
            painter.drawLine(13, 10, 29, 26)
            painter.drawLine(13, 26, 29, 10)


class RegionEditor(QDialog):
    selected = Signal(object, object)
    preview_ready = Signal(object)

    def __init__(self, screen, *, limit=None, snapshot=None, game=True):
        super().__init__()
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setGeometry(screen.geometry())
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.selection = QRect()
        self.editing = False
        self.drag = ""
        self.divider = None  # Native monitor x, not an offset from the ROI.
        self.manual = False
        self.frame = None
        self.preview = QImage()
        self.message = "拖动框选识别区域 · Esc 取消"
        self.toolbar = QFrame(self)
        self.toolbar.setFixedSize(92, 42)
        self.toolbar.setStyleSheet(
            "QFrame {background:#303030; border:1px solid #555; border-radius:9px;}"
        )
        self.cancel_button = ActionButton(self.toolbar, False)
        self.confirm_button = ActionButton(self.toolbar, True)
        self.cancel_button.clicked.connect(self.reject)
        self.confirm_button.clicked.connect(self.confirm)
        self.toolbar.hide()
        self.show()
        excluded = exclude_capture(self)
        name, monitor = monitor_for_window(int(self.winId()))
        self.area = limit or Region(
            name,
            tuple(monitor),
            (0, 0, monitor[2] - monitor[0], monitor[3] - monitor[1]),
        )
        self.sx = (monitor[2] - monitor[0]) / self.width()
        self.sy = (monitor[3] - monitor[1]) / self.height()
        x, y, r, b = self.area.crop
        self.bounds = QRect(
            round(x / self.sx),
            round(y / self.sy),
            round(r / self.sx) - round(x / self.sx),
            round(b / self.sy) - round(y / self.sy),
        )
        self.client = snapshot.client if snapshot else None
        self.game = game and (not snapshot or r - x > b - y)
        self.stop = threading.Event()
        self.finished.connect(lambda _: self.stop.set())
        self.preview_ready.connect(self.set_preview)
        if snapshot or excluded:
            threading.Thread(
                target=capture_preview,
                args=(self.area, snapshot, self.stop, self.preview_ready.emit),
                daemon=True,
                name="ROI-preview",
            ).start()
        else:
            self.set_preview(None)

    def set_preview(self, frame):
        if self.stop.is_set():
            return
        if frame is None:
            self.message = "预览不可用，可手动框选 · Esc 取消"
        else:
            self.frame = frame
            h, w = frame.shape[:2]
            self.preview = QImage(
                frame.data, w, h, frame.strides[0], QImage.Format.Format_RGB888
            )
            if not self.manual and not self.selection.isEmpty():
                self.detect()
        self.update()

    def crop(self):
        rect = self.selection
        x, y, r, b = self.area.crop
        return (
            max(x, round(rect.left() * self.sx)),
            max(y, round(rect.top() * self.sy)),
            min(r, round((rect.right() + 1) * self.sx)),
            min(b, round((rect.bottom() + 1) * self.sy)),
        )

    def detect(self):
        self.divider = None
        if self.frame is None or not self.game:
            return
        x, y, r, b = self.crop()
        ax, ay = self.area.crop[:2]
        split = locate_divider(
            self.frame[y - ay : b - ay, x - ax : r - ax], self.client
        )
        if split is not None:
            self.divider = x + split

    def handles(self):
        s = self.selection
        return {
            "lt": s.topLeft(),
            "rt": s.topRight(),
            "lb": s.bottomLeft(),
            "rb": s.bottomRight(),
            "t": QPoint(s.center().x(), s.top()),
            "b": QPoint(s.center().x(), s.bottom()),
            "l": QPoint(s.left(), s.center().y()),
            "r": QPoint(s.right(), s.center().y()),
        }

    def hit(self, point):
        for edge, center in self.handles().items():
            if (center - point).manhattanLength() <= 10:
                return edge
        if self.selection.contains(point):
            if (
                self.divider is not None
                and abs(point.x() - self.divider / self.sx) <= 10
            ):
                return "divider"
            return "move"
        return ""

    def paintEvent(self, event):
        p = QPainter(self)
        if not self.preview.isNull():
            p.drawImage(self.bounds, self.preview)
        p.save()
        p.setClipRegion(QRegion(self.rect()).subtracted(QRegion(self.selection)))
        p.fillRect(self.rect(), QColor(0, 0, 0, 108))
        p.restore()
        if not self.selection.isEmpty():
            p.fillRect(self.selection, QColor(0, 0, 0, 1))
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            p.setPen(QPen(BLUE, 2))
            p.drawRoundedRect(self.selection, 10, 10)
            if self.divider is not None:
                x = round(self.divider / self.sx)
                p.setPen(QPen(QColor("#14345b"), 4))
                p.drawLine(x, self.selection.top(), x, self.selection.bottom())
                p.setPen(QPen(QColor("#54e4ff"), 2))
                p.drawLine(x, self.selection.top(), x, self.selection.bottom())
                if self.editing:
                    grip = QRect(x - 10, self.selection.center().y() - 14, 21, 29)
                    p.setBrush(QColor("#14345b"))
                    p.drawRoundedRect(grip, 6, 6)
                    for dx in (-2, 2):
                        p.drawLine(x + dx, grip.top() + 8, x + dx, grip.bottom() - 8)
            if self.editing:
                p.setPen(QPen(BLUE, 1))
                p.setBrush(Qt.GlobalColor.white)
                for pt in self.handles().values():
                    p.drawEllipse(pt, 5, 5)
        hint = self.message
        if self.editing:
            hint = "拖动调整选区"
            if self.game:
                hint += (
                    " · 拖动分界线微调，右键移除"
                    if self.divider is not None
                    else " · 双击选区添加分界线"
                )
            hint += " · Enter 确认 · Esc 取消"
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(24, 29, 35, 215))
        tip = QRect(14, 12, p.fontMetrics().horizontalAdvance(hint) + 28, 32)
        p.drawRoundedRect(tip, 7, 7)
        p.setPen(Qt.GlobalColor.white)
        p.drawText(tip, Qt.AlignmentFlag.AlignCenter, hint)

    def position_toolbar(self):
        r = self.selection
        x = max(
            4,
            min(
                r.right() + 1 - self.toolbar.width(),
                self.width() - self.toolbar.width() - 4,
            ),
        )
        y = r.bottom() + 10
        if y + self.toolbar.height() > self.height() - 4:
            y = r.top() - self.toolbar.height() - 10
            if y < 4:
                y = max(4, r.bottom() - self.toolbar.height() - 10)
        self.toolbar.move(x, y)
        self.toolbar.show()

    def mousePressEvent(self, event):
        point = event.position().toPoint()
        if event.button() == Qt.MouseButton.RightButton and self.editing:
            if self.hit(point) == "divider":
                self.manual = True
                self.divider = None
                self.update()
            return
        if event.button() != Qt.MouseButton.LeftButton:
            return
        self.origin = point
        self.original = QRect(self.selection)
        self.drag = self.hit(point) if self.editing else "select"
        if self.drag:
            self.toolbar.hide()

    def mouseDoubleClickEvent(self, event):
        point = event.position().toPoint()
        if (
            self.editing
            and self.game
            and event.button() == Qt.MouseButton.LeftButton
            and self.selection.contains(point)
        ):
            self.drag = "divider"
            self.adjust(point)

    def adjust(self, pt):
        if self.drag == "divider":
            self.manual = True
            x, _, r, _ = self.crop()
            if r - x >= 40:
                self.divider = max(x + 20, min(r - 20, round(pt.x() * self.sx)))
        elif self.drag == "select":
            self.selection = (
                QRect(self.origin, pt).normalized().intersected(self.bounds)
            )
            self.detect()
        else:
            rect = QRect(self.original)
            bounds = self.bounds
            delta = pt - self.origin
            if self.drag == "move":
                rect.moveTo(
                    max(
                        bounds.left(),
                        min(rect.x() + delta.x(), bounds.right() - rect.width() + 1),
                    ),
                    max(
                        bounds.top(),
                        min(rect.y() + delta.y(), bounds.bottom() - rect.height() + 1),
                    ),
                )
            else:
                w, h = round(20 / self.sx) + 1, round(20 / self.sy) + 1
                if "l" in self.drag:
                    rect.setLeft(
                        max(
                            bounds.left(),
                            min(rect.right() - w + 1, rect.left() + delta.x()),
                        )
                    )
                if "r" in self.drag:
                    rect.setRight(
                        min(
                            bounds.right(),
                            max(rect.left() + w - 1, rect.right() + delta.x()),
                        )
                    )
                if "t" in self.drag:
                    rect.setTop(
                        max(
                            bounds.top(),
                            min(rect.bottom() - h + 1, rect.top() + delta.y()),
                        )
                    )
                if "b" in self.drag:
                    rect.setBottom(
                        min(
                            bounds.bottom(),
                            max(rect.top() + h - 1, rect.bottom() + delta.y()),
                        )
                    )
            self.selection = rect
            if not self.manual:
                self.detect()
            elif self.divider is not None:
                x, _, r, _ = self.crop()
                if not x + 20 <= self.divider <= r - 20:
                    self.divider = None
        self.update()

    def mouseMoveEvent(self, event):
        pt = event.position().toPoint()
        if self.drag:
            self.adjust(pt)
        elif self.editing:
            shape = Qt.CursorShape
            cursor = {
                "lt": shape.SizeFDiagCursor,
                "rb": shape.SizeFDiagCursor,
                "rt": shape.SizeBDiagCursor,
                "lb": shape.SizeBDiagCursor,
                "l": shape.SizeHorCursor,
                "r": shape.SizeHorCursor,
                "divider": shape.SizeHorCursor,
                "t": shape.SizeVerCursor,
                "b": shape.SizeVerCursor,
                "move": shape.SizeAllCursor,
            }
            self.setCursor(cursor.get(self.hit(pt), shape.ArrowCursor))

    def mouseReleaseEvent(self, event):
        if not self.drag or event.button() != Qt.MouseButton.LeftButton:
            return
        self.adjust(event.position().toPoint())
        self.drag = ""
        x, y, r, b = self.crop()
        if self.selection.isEmpty() or r - x < 20 or b - y < 20:
            self.message = "请至少框选 20 × 20 像素 · Esc 取消"
            self.selection = QRect()
            self.update()
            return
        self.editing = True
        self.position_toolbar()
        self.update()

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.confirm()
        else:
            super().keyPressEvent(event)

    def confirm(self):
        if not self.editing or self.drag:
            return
        region = Region(self.area.screen, self.area.monitor, self.crop())
        region.validate()
        x, _, r, _ = region.crop
        ratio = (self.divider - x) / (r - x) if self.divider is not None else None
        self.selected.emit(region, ratio)
        self.accept()
