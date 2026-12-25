
import pytest

from umaocr.core import TextLine, load_settings
from umaocr.engine import Engine
from umaocr.grouping import TextItem, group_lines


def paragraph_scene(h, gap):
    lines = []
    for offset, title in ((h, "左"), (h * 13, "右")):
        for y, width, text in ((h * 2, h * 8, title + "の長い文章"), (h * (3 + gap), h * 3, title + "の続き")):
            left = offset + (h * 10 - width) / 2
            box = tuple(round(v) for v in (left, y, left + width, y + h))
            lines.append(TextLine(text, .99, box))
    return lines


@pytest.mark.parametrize("h", [10, 18, 32, 48])
@pytest.mark.parametrize("gap", [0.15, 0.6, 0.8])
def test_centered_paragraphs_use_font_height_spacing_and_separate_buttons(h, gap):
    lines = paragraph_scene(h, gap)
    items = group_lines(lines)
    assert [item.text for item in items] == ["左の長い文章\n左の続き", "右の長い文章\n右の続き"]


def test_manual_gap_barrier_and_horizontal_fragments():
    lines = [TextLine("プラン", .99, (95, 25, 175, 49)),
             TextLine("育成", .99, (40, 27, 105, 51)),
             TextLine("シート", .99, (70, 63, 155, 87))]
    items = group_lines(lines)
    assert len(items) == 1 and items[0].text == "育成プラン\nシート"
    assert len(items[0].members) == 3  # Original membership and coordinates retained.
    assert len(group_lines(lines, manual_boxes=[(20, 55, 200, 58)])) == 2



def test_each_merged_button_queues_one_translation_not_one_per_line(tmp_path):
    (tmp_path / "config").mkdir()
    (tmp_path / "config/menu_ja_zh.json").write_text('{"entries": {}}', encoding="utf-8")
    engine = Engine(load_settings(), lambda event: None, root=tmp_path)
    engine.online = True
    lines = paragraph_scene(24, .6)
    try:
        assert engine.accept_ocr(engine.session, lines, 0, 1)
        assert [row["text"] for row in engine.rows] == ["左の長い文章\n左の続き", "右の長い文章\n右の続き"]
        assert len(engine.jobs) == 2
        assert all(len(row["members"]) == 2 for row in engine.rows)
    finally:
        engine.shutdown()


def test_horizontal_ascii_and_numbers_keep_token_boundaries():
    item = TextItem((TextLine("数値", .99, (10, 10, 50, 30)),
                     TextLine("10", .99, (55, 10, 75, 30)),
                     TextLine("20", .99, (80, 10, 100, 30))))
    assert item.text == "数値10 20"
    item = TextItem((TextLine("Skill", .99, (10, 10, 50, 30)),
                     TextLine("Pt", .99, (55, 10, 75, 30))))
    assert item.text == "Skill Pt"
