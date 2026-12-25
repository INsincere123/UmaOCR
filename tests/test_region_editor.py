"""Exercise the selection transaction without capturing or clicking the desktop."""

import os
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtCore import QPoint, QRect, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from umaocr import region_editor
from umaocr.core import Region

_APP = None


@pytest.fixture
def editor(monkeypatch):
    global _APP
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    _APP = QApplication.instance() or QApplication([])
    monitor = (100, 100, 1100, 850)
    monkeypatch.setattr(
        region_editor, "monitor_for_window", lambda _: ("test", monitor)
    )
    monkeypatch.setattr(region_editor, "exclude_capture", lambda _: True)
    monkeypatch.setattr(region_editor, "capture_preview", lambda *args: None)
    screen = SimpleNamespace(geometry=lambda: QRect(0, 0, 800, 600))
    area = Region("test", monitor, (50, 50, 950, 650))
    snapshot = SimpleNamespace(client=(150, 150, 1050, 750))
    dialog = region_editor.RegionEditor(screen, limit=area, snapshot=snapshot)
    pixels = np.full((600, 900, 3), 245, np.uint8)
    pixels[:, :405] = (35, 90, 120)
    pixels[60:100, 450:550] = 60
    dialog.set_preview(pixels)
    _APP.processEvents()
    yield dialog
    dialog.close()


def drag(editor, start, end):
    QTest.mousePress(editor, Qt.LeftButton, pos=start)
    QTest.mouseMove(editor, end)
    QTest.mouseRelease(editor, Qt.LeftButton, pos=end)


def test_preview_drag_adjust_and_confirm_at_fractional_dpi(editor):
    results = []
    editor.selected.connect(lambda region, ratio: results.append((region, ratio)))
    QTest.mousePress(editor, Qt.LeftButton, pos=QPoint(80, 50))
    QTest.mouseMove(editor, QPoint(310, 480))
    assert editor.divider is None
    QTest.mouseMove(editor, QPoint(710, 490))
    assert editor.divider == 455
    QTest.mouseRelease(editor, Qt.LeftButton, pos=QPoint(710, 490))
    assert editor.editing and editor.toolbar.isVisible() and not results
    drag(editor, QPoint(364, 200), QPoint(400, 220))
    assert editor.divider == 500
    drag(editor, editor.handles()["l"], QPoint(100, 270))
    assert editor.divider == 500
    assert not results
    editor.confirm_button.click()
    region, ratio = results[0]
    assert region.crop == (125, 62, 889, 614)
    assert ratio == pytest.approx((500 - 125) / (889 - 125))
    assert editor.stop.is_set()


@pytest.mark.parametrize("escape", [False, True])
def test_cancel_never_submits_selection(editor, escape):
    results = []
    editor.selected.connect(lambda *args: results.append(args))
    drag(editor, QPoint(750, 500), QPoint(45, 45))
    QTest.mouseClick(editor, Qt.RightButton, pos=QPoint(364, 200))
    assert editor.divider is None
    QTest.mouseDClick(editor, Qt.LeftButton, pos=QPoint(250, 200))
    QTest.mouseRelease(editor, Qt.LeftButton, pos=QPoint(250, 200))
    assert editor.divider == 312
    if escape:
        QTest.keyClick(editor, Qt.Key_Escape)
    else:
        editor.cancel_button.click()
    assert not results and editor.stop.is_set()


def test_outer_bounds_and_single_region_enter(editor):
    results = []
    editor.selected.connect(lambda *args: results.append(args))
    drag(editor, QPoint(1, 1), QPoint(300, 590))
    assert editor.divider is None
    assert editor.rect().contains(editor.toolbar.geometry())
    QTest.keyClick(editor, Qt.Key_Return)
    assert results[0][0].crop == (50, 50, 376, 650)
    assert results[0][1] is None
