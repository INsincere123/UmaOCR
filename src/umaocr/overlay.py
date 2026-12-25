"""Positioned translation rendering and real desktop-capture exclusion probing."""

import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from statistics import median

import numpy as np
from PySide6.QtCore import QObject, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontMetricsF,
    QImage,
    QPainter,
    QPainterPath,
    QTextLayout,
    QTextOption,
)
from PySide6.QtWidgets import QApplication, QWidget

from .capture import DxCapture, native_monitors, native_screen_name
from .core import MIN_FONT_PX, Region
from .subtitle_surface import build_surfaces
from .tracking import absolute_region, logical_rect
from .windows import exclude_capture


def screen_for(region):
    return next(
        (s for s in QApplication.screens() if native_screen_name(s) == region.screen),
        None,
    )


def qt_region(region):
    screen = screen_for(region)
    if screen is None:
        raise ValueError("找不到捕获区域对应的 Qt 显示器")
    return logical_rect(
        absolute_region(region), region.monitor, screen.geometry().getRect()
    )


@dataclass
class PlacedText:
    item_id: int
    rect: QRectF
    inner: QRectF
    layout: QTextLayout
    font_px: int
    review: bool


def text_layout(text, width, font_px, *, native=False):
    font = QFont(QApplication.font())
    font.setPixelSize(font_px)
    if native:
        font.setBold(True)
    layout = QTextLayout(text, font)
    option = QTextOption()
    option.setWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
    layout.setTextOption(option)
    layout.beginLayout()
    height, maximum, offset = 0.0, 0.0, 0.0
    ink_height = QFontMetricsF(font).tightBoundingRect("国あア").height()
    while True:
        line = layout.createLine()
        if not line.isValid():
            break
        line.setLineWidth(max(1.0, width))
        line.setPosition(QPointF(0, offset))
        height = max(height, offset + line.height())
        offset += min(line.height(), max(ink_height + 1, font_px * 1.08))
        maximum = max(maximum, line.naturalTextWidth())
    layout.endLayout()
    return layout, height, maximum


def available_rect(rect, row, bounds, sx, sy, *, relaxed=False):
    """Use existing panel geometry without treating nearby text as obstacles."""
    padding = max(12.0, rect.height()) if relaxed else max(4.0, rect.height() * 0.5)
    space = rect.adjusted(-padding, -padding, padding, padding).intersected(bounds)
    if row.get("container"):
        a, b, c, d = row["container"]
        container = QRectF(a * sx, b * sy, (c - a) * sx, (d - b) * sy)
        if container.contains(rect):
            if relaxed:
                margin = min(8.0, rect.height() * 0.5)
                container = container.adjusted(-margin, -margin, margin, margin)
            space = container.intersected(bounds)
    return space


def source_font_px(row, scale_y, maximum):
    """Estimate visible glyph size from individual OCR lines, not paragraph height.

    OCR boxes include detector padding. Match 80% of their median height to
    this Qt font's actual CJK ink height, after native-to-logical conversion.
    """
    heights = [
        member["box"][3] - member["box"][1]
        for member in row.get("members", ())
        if member["box"][3] > member["box"][1]
    ]
    if not heights:
        lines = max(1, len(row.get("text", "").splitlines()))
        heights = [(row["box"][3] - row["box"][1]) / lines]
    target = median(heights) * scale_y * 0.80
    font = QFont(QApplication.font())
    for size in range(max(MIN_FONT_PX, maximum), MIN_FONT_PX - 1, -1):
        font.setPixelSize(size)
        if QFontMetricsF(font).tightBoundingRect("国あア").height() <= target:
            return size
    return MIN_FONT_PX


def placement_key(row):
    return (
        row["id"], row.get("text_version"), row.get("text", ""),
        row["translated"], row["source"], tuple(row["box"]),
        tuple(row.get("container") or ()),
        tuple(row.get("ruby_boxes", ())), row.get("dialogue_locked", False),
        tuple(tuple(member["box"]) for member in row.get("members", ())),
    )


def place_items(rows, native_size, logical_size, font_px, *, manual_boxes=(), reuse=None, native=False):
    """Place independent rows, optionally reusing items within one layout context."""
    sx, sy = logical_size[0] / native_size[0], logical_size[1] / native_size[1]
    placed = []
    bounds = QRectF(0, 0, *logical_size)
    failures = []
    current = {}
    for row in rows:
        if not row["translated"] or row["source"] == "待确认":
            continue
        key = placement_key(row) if reuse is not None else None
        if reuse is not None and key in reuse:
            item = reuse[key]
            current[key] = item
            placed.append(item)
            continue
        x1, y1, x2, y2 = row["box"]
        rect = QRectF(x1 * sx, y1 * sy, (x2 - x1) * sx, (y2 - y1) * sy)
        rect = rect.intersected(bounds)
        if rect.isEmpty():
            failures.append("坐标越界")
            continue
        space = available_rect(rect, row, bounds, sx, sy)
        relaxed_space = available_rect(rect, row, bounds, sx, sy, relaxed=True)
        chosen = None
        # Try all readable sizes inside the source box before enlarging it.
        candidates = (rect, space, relaxed_space)
        starting_size = source_font_px(row, sy, font_px)
        for candidate in candidates:
            for size in range(starting_size, MIN_FONT_PX - 1, -1):
                inner = candidate.adjusted(1, 0.5, -1, -0.5)
                layout, height, width = text_layout(
                    row["translated"].replace("\n", "\u2028"), inner.width(), size, native=native
                )
                if (
                    inner.width() <= 0
                    or height > inner.height() + 0.01
                    or width > inner.width() + 0.01
                ):
                    continue
                # Fill only the ink plus the space actually needed by the
                # translation, rather than painting an entire dialogue panel.
                draw_width = max(rect.width(), width + 2)
                draw_height = max(rect.height(), height + 1)
                left = max(
                    candidate.left(),
                    min(rect.left() - 1, candidate.right() - draw_width),
                    # A short translation still needs to cover the rightmost
                    # source glyph. Padding the left without increasing width
                    # used to leave a 1px strip of original ink exposed.
                    rect.right() - draw_width,
                )
                top = max(
                    candidate.top(),
                    min(
                        rect.center().y() - draw_height / 2,
                        candidate.bottom() - draw_height,
                    ),
                )
                target = QRectF(left, top, draw_width, draw_height)
                if not candidate.adjusted(-0.01, -0.01, 0.01, 0.01).contains(target):
                    continue
                chosen = (target, layout)
                break
            if chosen is not None:
                break
        if chosen is None:
            # Keep the same wrapping and minimum readable font. A dense result
            # grows its box instead of being discarded for lack of free space.
            size = MIN_FONT_PX
            available_width = max(rect.width(), relaxed_space.width(), 3.0)
            layout, height, width = text_layout(
                row["translated"].replace("\n", "\u2028"), available_width - 2, size, native=native
            )
            draw_width = max(rect.width(), width + 2)
            draw_height = max(rect.height(), height + 1)
            left = max(bounds.left(), min(rect.left(), bounds.right() - draw_width))
            top = max(bounds.top(), min(rect.top(), bounds.bottom() - draw_height))
            chosen = (QRectF(left, top, draw_width, draw_height), layout)
        target, layout = chosen
        inner = target.adjusted(1, 0.5, -1, -0.5)
        if native:
            spare = max(0, inner.height() - height)
            gaps = max(0, layout.lineCount() - 1)
            leading = min(size * 0.32, spare / max(1, gaps))
            inner.translate(0, (spare - leading * gaps) / 2)
            center = len(row.get("text", "")) <= 12 and len(row.get("members", ())) <= 2
            for i in range(layout.lineCount()):
                line = layout.lineAt(i)
                padding = (inner.width() - line.naturalTextWidth()) / 2 if center else 0
                line.setPosition(QPointF(max(0, padding), line.y() + i * leading))
        if native and row.get("ruby_boxes"):
            # The detector can clip strokes when two baselines are very close.
            pad = max(1, round(starting_size * .16))
            target = target.adjusted(-pad, -pad, pad, pad).intersected(bounds)
        item = PlacedText(
            row["id"], target, inner,
            layout, size, row["source"] == "术语待核对",
        )
        placed.append(item)
        if reuse is not None:
            current[key] = item
    if reuse is not None:
        reuse.clear()
        reuse.update(current)
    return placed, (
        f"{len(failures)} 条译文坐标位于识别区域外，请重新框选"
        if failures else ""
    )


def ruby_ink_boxes(boxes, readings):
    """Include clipped strokes and undetected readings on the same baseline."""
    expanded = []
    for left, top, right, bottom in boxes:
        height = bottom - top
        pad = max(1, round(height * .14))
        above = [y for x, y, end, base in readings
                 if left <= (x + end) / 2 <= right and y < top
                 and abs(base - top) <= height * .24]
        expanded.append((left - pad, min([top, *above]) - pad,
                         right + pad, bottom + pad))
    return expanded + list(readings)


class OriginalOverlay(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowTransparentForInput
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.placed = []
        self.opacity = 82
        self.excluded = False
        self.signature = None
        self.placement_context = None
        self.placement_cache = {}
        self.style = "classic"
        self.surfaces = {}
        self.specs = []
        self.keys = {}
        self.waiting = False
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="subtitle")
        self.pending = None
        self.future = None
        self.poll = QTimer(self)
        self.poll.timeout.connect(self.finish_surfaces)

    def closeEvent(self, event):
        self.poll.stop()
        self.pending = None
        self.worker.shutdown(wait=False, cancel_futures=True)
        super().closeEvent(event)

    def surface_specs(self, rows, native_size, logical_size, region):
        sx, sy = (a / b for a, b in zip(native_size, logical_size))
        by_id = {row["id"]: row for row in rows}
        self.specs = []
        self.keys = {}
        for item in self.placed:
            row = by_id[item.item_id]
            r = item.rect
            x, y = round(r.left() * sx), round(r.top() * sy)
            right = min(native_size[0], round(r.right() * sx))
            bottom = min(native_size[1], round(r.bottom() * sy))
            box = (x, y, right, bottom)
            boxes = [m["box"] for m in row.get("members") or [row]]
            if row.get("ruby_boxes"):
                boxes = ruby_ink_boxes(boxes, row["ruby_boxes"])
            lines = tuple(
                (max(0, a-x), max(0, b-y), max(0, min(c, right)-x),
                 max(0, min(d, bottom)-y))
                for a, b, c, d in boxes
            )
            key = (region, self.style, placement_key(row), box)
            self.keys[item.item_id] = key
            self.specs.append((key, box, lines, row.get("dialogue_locked", False)))
        self.surfaces = {k: self.surfaces[k] for k in self.keys.values()
                         if k in self.surfaces}

    def refresh_surfaces(self, frame, native_size):
        if (self.style == "classic" or not self.specs or frame is None
                or frame.shape != (*native_size[::-1], 3)):
            self.pending = None
            self.waiting = False
            self.surfaces.clear()
            return
        # At most one worker and one replaceable request, even during scrolling.
        self.waiting = True
        self.pending = (self.signature, frame, self.specs, self.style)
        if self.future is None:
            self.start_surfaces()

    def start_surfaces(self):
        self.job_signature, frame, specs, style = self.pending
        self.pending = None
        self.future = self.worker.submit(build_surfaces, frame, specs, style,
                                         self.surfaces.copy())
        self.poll.start(16)

    def finish_surfaces(self):
        if not self.future.done():
            return
        self.poll.stop()
        future, self.future = self.future, None
        try:
            surfaces = future.result()
        except Exception:
            logging.exception("字幕背景处理失败")
            surfaces = self.surfaces.copy()
            self.update()
        if self.waiting:
            # Keep completed siblings when a batch updates only one translation.
            self.waiting = self.job_signature != self.signature
            if self.waiting:
                surfaces = {**self.surfaces, **{k: surfaces[k] for k in self.keys.values()
                                                if k in surfaces}}
            elif not surfaces:
                self.update()
            if any(self.surfaces.get(k) is not v for k, v in surfaces.items()) or (
                self.surfaces.keys() != surfaces.keys()
            ):
                self.surfaces = surfaces
                self.update()
        if self.pending is not None:
            self.start_surfaces()

    def prepare(self, rows, region, font_px, opacity, *, manual_boxes=(), dpi=None,
                style="classic", frame=None):
        x, y, width, height = qt_region(region)
        native_size = (region.crop[2] - region.crop[0], region.crop[3] - region.crop[1])
        context = (style, region.screen, native_size, (width, height), font_px, dpi,
                   QApplication.font().key(), tuple(tuple(box) for box in manual_boxes))
        rect = (x, y, width, height)
        signature = (tuple(map(placement_key, rows)), region, rect, context, opacity, frame is not None)
        if signature == self.signature:
            self.refresh_surfaces(frame, native_size)
            return self.last_reason
        if context != self.placement_context:
            self.placement_cache.clear()
            self.placement_context = context
        self.setGeometry(*rect)
        self.opacity = opacity
        self.placed, reason = place_items(
            rows, native_size, (width, height), font_px,
            manual_boxes=manual_boxes, reuse=self.placement_cache, native=style != "classic",
        )
        self.signature = signature
        self.style = style
        self.surface_specs(rows, native_size, (width, height), region)
        self.refresh_surfaces(frame, native_size)
        self.update()
        self.last_reason = reason
        return reason

    def reveal(self):
        if self.isVisible() and self.excluded:
            return True
        self.excluded = exclude_capture(self)
        if self.excluded:
            self.show()
            self.excluded = exclude_capture(self)
        if not self.excluded:
            self.hide()
        return self.excluded

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        visible = [item for item in self.placed
                   if not self.waiting or self.keys[item.item_id] in self.surfaces]
        for item in visible:
            surface = self.surfaces.get(self.keys[item.item_id])
            alpha = round(self.opacity * 255 / 100)
            if surface is None:
                painter.fillRect(item.rect, QColor(16, 21, 29, alpha))
                continue
            path = QPainterPath()
            radius = min(6, item.rect.height() / 5)
            path.addRoundedRect(item.rect, radius, radius)
            if surface.image is not None:
                data = surface.image
                fmt = (QImage.Format.Format_RGBA8888 if self.style == "native"
                       else QImage.Format.Format_RGB888)
                image = QImage(data.data, data.shape[1], data.shape[0], data.strides[0], fmt)
                if self.style == "native":
                    painter.drawImage(item.rect, image)
                    continue
                painter.save()
                painter.setClipPath(path)
                painter.drawImage(item.rect, image)
                painter.restore()
            painter.fillPath(path, QColor(*surface.background, alpha))
        # Draw every background first so a later overlapping background cannot
        # erase an earlier translation. Glyph overlap does not suppress any item.
        for item in visible:
            if item.review:
                painter.setPen(QColor("#ffc861"))
                painter.drawRect(item.rect.adjusted(0.5, 0.5, -0.5, -0.5))
            surface = self.surfaces.get(self.keys[item.item_id])
            painter.setPen(QColor(*surface.foreground) if surface else QColor("#f4f7fa"))
            item.layout.draw(painter, item.inner.topLeft())


class ProbePatch(QWidget):
    def __init__(self, rect, color, *, transparent=False):
        super().__init__()
        flags = (
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        if transparent:
            flags |= Qt.WindowType.WindowTransparentForInput
        self.setWindowFlags(flags)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setGeometry(*rect)
        self.color = QColor(*color)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), self.color)


class ExclusionProbe(QObject):
    control_sampled = Signal(object, bool, str)
    sampled = Signal(object, bool, str)
    finished = Signal()

    def __init__(self, parent=None, capture_factory=DxCapture):
        super().__init__(parent)
        self.capture_factory = capture_factory
        self.results = {}
        self.busy = False
        self.patches = []
        self.cancelled = False
        self.sampled.connect(self.complete)
        self.control_sampled.connect(self.control_complete)

    @staticmethod
    def key(region, dpi=96):
        return (region.screen, tuple(region.monitor), dpi)

    def ensure(self, region, dpi=96):
        key = self.key(region, dpi)
        if key in self.results:
            return self.results[key]
        if self.busy:
            return (False, "正在验证捕获排除")
        screen = screen_for(region)
        if screen is None:
            return (False, "无法定位显示器，原位置字幕未显示")
        self.busy = True
        area = screen.availableGeometry()
        rect = (area.x() + 12, area.y() + 12, 64, 64)
        base = ProbePatch(rect, (23, 89, 141))
        top = ProbePatch(rect, (215, 31, 107), transparent=True)
        self.patches = [base, top]
        base.show()
        top.show()
        geometry = screen.geometry()
        monitor = region.monitor
        sx = (monitor[2] - monitor[0]) / geometry.width()
        sy = (monitor[3] - monitor[1]) / geometry.height()
        crop = (
            round((rect[0] - geometry.x() + 8) * sx),
            round((rect[1] - geometry.y() + 8) * sy),
            round((rect[0] - geometry.x() + 56) * sx),
            round((rect[1] - geometry.y() + 56) * sy),
        )
        self.probe_region = Region(region.screen, region.monitor, crop)
        QTimer.singleShot(
            120,
            lambda: self.launch(
                lambda: self.sample(key, (215, 31, 107), self.control_sampled)
            ),
        )
        return (False, "正在验证捕获排除")

    def sample(self, key, color, signal):
        capture = None
        passed, reason = False, "实际截图未匹配测试底图，原位置字幕未显示"
        try:
            capture = self.capture_factory(self.probe_region)
            for _ in range(5):
                if self.cancelled:
                    break
                frame = capture.grab()
                if frame is not None:
                    matches = (
                        np.max(np.abs(frame.astype(np.int16) - np.array(color)), axis=2)
                        <= 8
                    )
                    passed = float(matches.mean()) >= 0.98
                    if passed:
                        reason = "实际截图捕获排除通过"
                        break
                time.sleep(0.08)
        except Exception as error:
            reason = f"捕获排除验证失败：{error}"
        finally:
            if capture:
                capture.close()
        signal.emit(key, passed, reason)

    def control_complete(self, key, passed, reason):
        if self.cancelled:
            return
        if not passed:
            self.complete(key, False, "未能验证测试覆盖层可见，原位置字幕未显示")
        elif not self.patches or not exclude_capture(self.patches[1]):
            self.complete(key, False, "系统拒绝捕获排除，原位置字幕未显示")
        else:
            QTimer.singleShot(
                120,
                lambda: self.launch(
                    lambda: self.sample(key, (23, 89, 141), self.sampled)
                ),
            )

    def launch(self, sample):
        if not self.cancelled:
            self.worker = threading.Thread(target=sample, daemon=True)
            self.worker.start()

    def complete(self, key, passed, reason):
        # Ignore a monitor change during the probe and validate the new setup.
        if native_monitors().get(key[0]) != key[1]:
            passed, reason = False, "显示器配置变化，需要重新验证捕获排除"
        self.results[key] = (passed, reason)
        for patch in self.patches:
            patch.close()
            patch.deleteLater()
        self.patches = []
        self.busy = False
        if not self.cancelled:
            self.finished.emit()

    def close(self):
        self.cancelled = True
        for patch in self.patches:
            patch.close()
        worker = getattr(self, "worker", None)
        # A queued GUI signal does not own the worker; wait for its capture
        # handle before QApplication teardown. Bounded by the five short grabs.
        if worker and worker.is_alive():
            worker.join(timeout=2)
