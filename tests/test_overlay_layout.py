import os
from pathlib import Path

import pytest
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QFont, QFontDatabase, QRawFont
from PySide6.QtWidgets import QApplication

from umaocr.overlay import OriginalOverlay, place_items, source_font_px

_APP = None


@pytest.fixture(scope="module", autouse=True)
def qt_app():
    global _APP
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    _APP = QApplication.instance() or QApplication([])
    if not QFontDatabase.families():
        path = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts/msyh.ttc"
        font_id = QFontDatabase.addApplicationFont(str(path))
        families = QFontDatabase.applicationFontFamilies(font_id)
        assert families, "Layout verification requires a real CJK font"
        _APP.setFont(QFont(families[0]))
    return _APP


def row(item_id, text, box, source="模型翻译"):
    return {
        "id": item_id,
        "text_version": 1,
        "translated": text,
        "box": box,
        "source": source,
    }


def test_offscreen_layout_uses_real_chinese_glyphs_not_placeholder_boxes():
    raw = QRawFont.fromFont(QApplication.font())
    assert raw.familyName() and raw.supportsCharacter(ord("国"))


def test_multiline_translation_fits_without_truncating_digits_or_negative_conditions():
    rows = [row(1, "速度提高10，体力不会下降。\n技能点增加100。", (20, 20, 500, 140))]
    placed, reason = place_items(rows, (600, 300), (400, 200), 24)
    assert not reason and len(placed) == 1
    assert 12 <= placed[0].font_px <= 24
    assert placed[0].layout.text() == rows[0]["translated"].replace("\n", "\u2028")
    assert QRectF(0, 0, 400, 200).contains(placed[0].rect)


def test_duplicate_text_has_independent_positions_and_waiting_rows_do_not_cover_source():
    rows = [
        row(1, "恢复体力", (10, 10, 240, 60)),
        row(2, "恢复体力", (10, 90, 240, 140)),
        row(3, "", (10, 170, 240, 220)),
    ]
    placed, reason = place_items(rows, (300, 300), (300, 300), 20)
    assert not reason and [x.item_id for x in placed] == [1, 2]
    assert placed[0].rect != placed[1].rect
    assert place_items(
        [row(1, "候选", (10, 10, 240, 60), "待确认")], (300, 300), (300, 300), 20
    ) == ([], "")


@pytest.mark.parametrize(
    "rows",
    [
        [row(1, "很长的中文译文" * 40, (10, 10, 40, 25))],
        [row(1, "一", (10, 10, 200, 60)), row(2, "二", (30, 20, 220, 70))],
        [row(1, "越界", (10, 10, 400, 70))],
    ],
)
def test_overflow_conflicts_and_partial_bounds_keep_every_translation(rows):
    placed, reason = place_items(rows, (300, 300), (300, 300), 20)
    assert not reason and len(placed) == len(rows)
    assert [item.layout.text() for item in placed] == [item["translated"] for item in rows]


def test_overlay_is_unconditionally_click_through_and_does_not_take_focus():
    overlay = OriginalOverlay()
    try:
        flags = overlay.windowFlags()
        assert flags & Qt.WindowType.WindowTransparentForInput
        assert flags & Qt.WindowType.WindowDoesNotAcceptFocus
        assert overlay.testAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        assert overlay.focusPolicy() == Qt.FocusPolicy.NoFocus
    finally:
        overlay.close()


def test_small_ink_at_150_percent_dpi_stays_compact_without_fallback():
    item = row(1, "伊丽莎白女王杯", (938, 465, 1096, 488))
    item["container"] = (913, 450, 1325, 503)
    placed, reason = place_items([item], (1381, 982), (921, 655), 20)
    assert not reason and len(placed) == 1
    assert 8 <= placed[0].font_px < 20
    assert placed[0].rect.height() >= (488 - 465) * 655 / 982 - 0.01
    assert placed[0].layout.text() == item["translated"]


def test_single_overflow_keeps_complete_text_and_other_items():
    rows = [
        row(1, "太长的译文" * 200, (10, 10, 80, 40)),
        row(2, "有效译文", (10, 100, 200, 150)),
        row(3, "", (10, 160, 200, 190)),
    ]
    placed, reason = place_items(rows, (300, 300), (300, 300), 20)
    assert not reason and [item.item_id for item in placed] == [1, 2]
    assert placed[0].layout.text() == rows[0]["translated"]
    assert placed[0].font_px == 8


def test_source_font_matches_small_labels_and_large_dialogue_with_a_ceiling():
    small = row(1, "小字", (10, 10, 110, 24))
    large = row(2, "对白", (10, 100, 110, 140))
    assert 8 <= source_font_px(small, 1, 32) < source_font_px(large, 1, 32) <= 32
    assert source_font_px(large, 1, 16) == 16
    assert source_font_px(small, 0.5, 32) == 8
    placed, reason = place_items([small, large], (300, 300), (300, 300), 32)
    assert not reason and placed[0].font_px < placed[1].font_px


def test_multiline_font_uses_median_member_height_not_union_or_one_outlier():
    paragraph = row(1, "完整对白", (10, 10, 250, 140))
    paragraph["members"] = [
        {"box": (10, 10, 250, 24)},
        {"box": (10, 50, 250, 64)},
        {"box": (10, 80, 250, 140)},
    ]
    single = row(2, "单行", (10, 10, 250, 24))
    assert source_font_px(paragraph, 1, 32) == source_font_px(single, 1, 32)


def test_font_estimate_uses_physical_to_logical_dpi_scale():
    physical = row(1, "文字", (15, 15, 300, 60))
    logical = row(1, "文字", (10, 10, 200, 40))
    assert source_font_px(physical, 2 / 3, 32) == source_font_px(logical, 1, 32)


def test_changed_member_heights_recompute_layout_even_with_same_union(monkeypatch):
    from umaocr import overlay
    from umaocr.core import Region

    monkeypatch.setattr(overlay, "qt_region", lambda region: (0, 0, 600, 300))
    item = row(1, "两行\n译文", (10, 10, 250, 110))
    item["members"] = [{"box": (10, 10, 250, 24)}, {"box": (10, 96, 250, 110)}]
    widget = OriginalOverlay()
    try:
        region = Region("test", (0, 0, 600, 300), (0, 0, 600, 300))
        widget.prepare([item], region, 32, 82)
        previous_size = widget.placed[0].font_px
        item["members"] = [{"box": (10, 10, 250, 50)}, {"box": (10, 70, 250, 110)}]
        widget.prepare([item], region, 32, 82)
        assert widget.placed[0].font_px > previous_size
    finally:
        widget.close()


def test_dense_labels_with_minor_overlap_keep_both_translations():
    rows = [
        row(1, "速度提高", (10, 10, 150, 40)),
        row(2, "恢复体力", (10, 35, 150, 65)),
    ]
    placed, reason = place_items(rows, (300, 300), (300, 300), 16)
    assert not reason and [item.item_id for item in placed] == [1, 2]
    assert placed[0].rect.intersects(placed[1].rect)
    assert placed[0].layout.text() == "速度提高"
    assert placed[1].layout.text() == "恢复体力"


def test_short_translation_stays_in_source_box_before_expanding():
    item = row(1, "技能点", (20, 20, 50, 34))
    item["container"] = (18, 18, 52, 36)
    placed, reason = place_items([item], (300, 300), (300, 300), 16)
    assert not reason and len(placed) == 1
    assert placed[0].layout.text() == item["translated"]
    assert QRectF(20, 20, 30, 14).contains(placed[0].rect)
    assert 8 <= placed[0].font_px <= 11


@pytest.mark.parametrize("logical_size", [(271, 79), (181, 53)])
@pytest.mark.parametrize(
    "translated",
    [
        "活动，要不要去看看？\n期间限定……也就是说只能趁现在享受。\n这样的活动可不能错过呢♪",
        "活动，要不要一起去看看呢？\n期间限定……也就是说，只有现在才能好好享受。\n这样难得的机会，我可不能错过呀♪",
    ],
)
def test_user_compact_three_line_dialogue_fits_original_box(logical_size, translated):
    item = row(
        1,
        translated,
        (7, 10, 257, 72),
    )
    item["members"] = [
        {"box": (8, 10, 225, 30)},
        {"box": (7, 31, 257, 51)},
        {"box": (7, 52, 193, 72)},
    ]
    placed, reason = place_items([item], (271, 79), logical_size, 14)
    assert not reason and len(placed) == 1
    assert placed[0].layout.text() == item["translated"].replace("\n", "\u2028")
    assert 8 <= placed[0].font_px <= 14
    assert placed[0].rect.width() <= 250 * logical_size[0] / 271 + 0.01
    assert placed[0].rect.height() <= 62 * logical_size[1] / 79 + 0.01
    for index in range(placed[0].layout.lineCount()):
        line = placed[0].layout.lineAt(index)
        assert line.y() + line.height() <= placed[0].inner.height() + 0.01


@pytest.mark.parametrize("second", [(0, 10, 100, 30), (0, 2, 100, 22), (0, 0, 100, 20)])
def test_any_overlap_keeps_both_translations(second):
    placed, reason = place_items(
        [row(1, "完整译文一", (0, 0, 100, 20)), row(2, "完整译文二", second)],
        (300, 300), (300, 300), 16,
    )
    assert not reason and [item.item_id for item in placed] == [1, 2]


def test_tiny_detector_overflow_at_roi_boundary_does_not_force_fallback():
    placed, reason = place_items(
        [row(1, "完整译文", (-1, 10, 140, 45))], (300, 300), (300, 300), 16
    )
    assert not reason and len(placed) == 1
    assert QRectF(0, 0, 300, 300).contains(placed[0].rect)


def test_manually_corrected_small_low_confidence_label_is_not_ignored_as_noise():
    native, rows = (400, 200), [row(1, "标题", (5, 5, 90, 25)), row(2, "正文", (5, 30, 90, 60))]
    corrected = row(99, "＋", (100, 100, 105, 105), "人工修正")
    corrected["confidence"] = .1
    placed, reason = place_items([*rows, corrected], native, native, 24)
    assert not reason and {item.item_id for item in placed} == {1, 2, 99}


def test_overlay_reuses_unchanged_items_and_invalidates_on_dpi_change(monkeypatch):
    monkeypatch.setattr("umaocr.overlay.qt_region", lambda region: (0, 0, 300, 200))
    from umaocr.core import Region

    region = Region("one", (0, 0, 300, 200), (0, 0, 300, 200))
    widget = OriginalOverlay()
    rows = [row(1, "第一行", (10, 10, 100, 45)), row(2, "第二行", (10, 60, 100, 95))]
    try:
        widget.prepare(rows, region, 14, 82, dpi=96)
        first, second = widget.placed
        rows[1] = dict(rows[1], translated="新译文")
        widget.prepare(rows, region, 14, 82, dpi=96)
        assert widget.placed[0] is first and widget.placed[1] is not second
        widget.prepare(rows, region, 14, 82, dpi=144)
        assert widget.placed[0] is not first
    finally:
        widget.close()


@pytest.mark.parametrize("name,box", [
    ("dialogue", (26, 50, 455, 80)),
    ("event-slanted", (27, 45, 282, 65)),
    ("menu-multiline", (162, 139, 324, 173)),
])
def test_native_surface_preserves_background_and_matches_ink(name, box):
    import cv2
    import numpy as np

    from umaocr.subtitle_surface import analyze

    path = Path(__file__).parent / "fixtures" / "game_text" / (name + ".png")
    x, y, right, bottom = box
    pixels = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), 1)[y:bottom, x:right, ::-1]
    surface = analyze(pixels.copy(), [(0, 0, right - x, bottom - y)], "native")
    r, g, b = surface.foreground
    assert r > g > b and 100 < r < 150
    alpha = surface.image[:, :, 3]
    assert (alpha[pixels[:, :, 1] < 100] == 255).all()
    assert (alpha == 0).mean() > 0.2
    assert surface.image[:, :, 1][alpha != 0].mean() > 185


def test_surface_refresh_reuses_static_pixels_and_discards_changed_translation(monkeypatch):
    import numpy as np

    from umaocr import overlay
    from umaocr.core import Region

    monkeypatch.setattr(overlay, "qt_region", lambda region: (0, 0, 150, 50))
    widget = OriginalOverlay()
    region = Region("test", (0, 0, 300, 100), (0, 0, 300, 100))
    frame = np.full((100, 300, 3), 240, dtype=np.uint8)
    rows = [row(1, "菜单", (10, 10, 140, 80)), row(2, "道具", (160, 10, 290, 80))]

    def prepare(style="native"):
        widget.prepare(rows, region, 20, 82, style=style, frame=frame.copy())

    def finish():
        widget.future.result(timeout=3)
        widget.finish_surfaces()

    try:
        prepare()
        finish()
        first, second = widget.surfaces.values()
        assert first.image is None  # No detectable text, use a tinted plate.
        assert widget.placed[0].layout.lineAt(0).x() > 0
        frame[20:60, 35:42] = 10
        prepare()
        finish()
        a, b = widget.surfaces.values()
        assert a is not first and a.image is not None and b is second
        prepare("glass")
        old_key = widget.keys[1]
        rows[0]["translated"] = "修正"
        prepare("glass")
        finish()
        assert old_key not in widget.surfaces
        finish()
        assert widget.surfaces[widget.keys[1]].image.shape == (70, 130, 3)
        prepare("simple")
        finish()
        assert widget.surfaces[widget.keys[1]].image is None
        prepare("classic")
        assert not widget.surfaces and widget.future is None
    finally:
        widget.close()


def test_native_ruby_repairs_annotation_and_clipped_body_strokes(monkeypatch):
    import cv2
    import numpy as np

    from umaocr import overlay
    from umaocr.core import Region

    path = Path(__file__).parent / "fixtures" / "game_text" / "dialogue-ruby.png"
    frame = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), 1)[:, :, ::-1].copy()
    h, w = frame.shape[:2]
    monkeypatch.setattr(overlay, "qt_region", lambda region: (0, 0, w, h))
    region = Region("test", (0, 0, w, h), (0, 0, w, h))
    item = row(1, "就算你忘了带备用蹄铁，我也没法借给你了。", (63, 111, 512, 206))
    item["members"] = [{"box": b} for b in (
        (63, 111, 506, 137), (63, 147, 512, 169), (63, 184, 328, 206)
    )]
    widget = OriginalOverlay()
    try:
        for readings in [((209, 136, 242, 151), (275, 139, 314, 150)), ((275, 139, 314, 150),)]:
            item["ruby_boxes"] = readings
            widget.prepare([item], region, 22, 66, style="native", frame=frame)
            widget.future.result(timeout=3)
            widget.finish_surfaces()
            surface = widget.surfaces[widget.keys[1]]
            x, y, right, bottom = widget.specs[0][1]
            ink = frame[y:bottom, x:right, 1] < 100
            assert np.all(surface.image[:, :, 3][ink] == 255)
            assert np.all(surface.image[:, :, 1][ink] > 160)
    finally:
        widget.close()


def test_native_surface_light_jitter_and_one_failed_repair_hold_last_good():
    import numpy as np

    from umaocr.subtitle_surface import stable_surface

    pixels = np.full((32, 100, 3), 235, np.uint8)
    pixels[5:26, 10:14] = (120, 60, 30)
    boxes = [(0, 0, 100, 32)]
    original = stable_surface(pixels, boxes, "native", None)
    assert original.image is not None
    assert stable_surface(pixels + 2, boxes, "native", original) is original
    light = pixels.copy()
    light[0, 0] = 0
    assert stable_surface(light, boxes, "native", original) is original
    failed = np.full_like(pixels, 235)
    held = stable_surface(failed, boxes, "native", original)
    assert held.image is original.image and held.confirming_switch
    restored = stable_surface(pixels, boxes, "native", held)
    assert not restored.confirming_switch and restored.image is original.image
    fallback = stable_surface(failed, boxes, "native", held)
    assert fallback.image is None
    assert stable_surface(pixels, boxes, "native", fallback).image is not None


def test_completed_dialogue_reuses_ink_mask_but_refreshes_translucent_background():
    import cv2
    import numpy as np

    from umaocr.subtitle_surface import stable_surface

    path = Path(__file__).parent / "fixtures" / "game_text" / "dialogue-vodka.png"
    frame = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), 1)[:, :, ::-1].copy()
    pixels = frame[70:167, 68:512].copy()
    lines = [(1, 0, 161, 28), (0, 37, 444, 63), (3, 75, 368, 97)]
    first = stable_surface(pixels, lines, "native", None, locked=True)
    assert first.image is not None
    moving = pixels.copy()
    moving[moving.min(axis=2) > 180] = (209, 212, 220)
    second = stable_surface(moving, lines, "native", first, locked=True)
    assert first.foreground == second.foreground
    assert np.array_equal(first.image[:, :, 3], second.image[:, :, 3])
    ink = first.image[:, :, 3] > 0
    assert np.mean(np.abs(first.image[ink, :3].astype(float) - second.image[ink, :3])) > 5
