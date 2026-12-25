import json
import random
from pathlib import Path

import pytest

from umaocr.core import TextLine, load_settings
from umaocr.engine import Engine
from umaocr.grouping import group_lines
from umaocr.ocr_grouping import GroupingRules, group_ocr_lines, member, paragraph_text


def line(text, box, confidence=.99):
    return TextLine(text, confidence, box)


def record_lines(scale=1):
    path = Path(__file__).parent / "fixtures/game_text/record-list.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    return [line(p["text"], tuple(round(v * scale) for v in p["box"]), p["confidence"])
            for p in data["lines"]]


@pytest.mark.parametrize("scale", [.6, .8, 1, 1.25, 1.5, 2])
def test_original_ocr_data_needs_no_pixels_and_keeps_title_boundaries(scale):
    lines = record_lines(scale)
    original = list(lines)
    random.Random(9).shuffle(lines)
    groups = group_ocr_lines(lines)
    meaningful = [parts for parts in groups if any(member(p) for p in parts)]
    assert [len(parts) for parts in meaningful] == [1, 3, 1, 3, 1, 1, 1, 3]
    for parts, indices in zip(meaningful[1::2], ((1, 2, 3), (6, 7, 8), (10,), (12, 13, 14))):
        assert parts == tuple(original[i] for i in indices)
        assert paragraph_text(parts) == "\n".join(original[i].text for i in indices)
    assert {id(p) for parts in groups for p in parts} == {id(p) for p in lines}


def test_fragments_form_a_row_before_indented_continuation_and_keep_ascii_fields():
    lines = [line("の文章", (250, 9, 400, 29)), line("先頭", (100, 10, 240, 30)),
             line("次の行", (55, 35, 300, 55)), line("続き", (55, 60, 130, 80))]
    groups = group_ocr_lines(lines)
    assert len(groups) == 1
    assert paragraph_text(groups[0]) == "先頭の文章\n次の行\n続き"
    fields = [line("10", (10, 10, 40, 30)), line("20", (45, 10, 75, 30)),
              line("hello", (80, 10, 125, 30)), line("world", (130, 10, 180, 30))]
    assert paragraph_text(group_ocr_lines(fields)[0]) == "10 20 hello world"


def test_two_columns_are_grouped_independently_instead_of_interleaving():
    lines = [line("左の文章", (10, 10, 180, 30)), line("右の文章", (300, 10, 480, 30)),
             line("左の続き", (10, 40, 180, 60)), line("右の続き", (300, 40, 480, 60))]
    groups = group_ocr_lines(lines)
    assert [paragraph_text(p) for p in groups] == ["左の文章\n左の続き", "右の文章\n右の続き"]
    # An enclosing panel may be explicitly ambiguous: retain each row.
    assert len(group_ocr_lines(lines, rules=GroupingRules(reject_parallel=True))) == 4


def test_standalone_advance_symbol_does_not_veto_a_short_tail_as_a_parallel_column():
    lines = [line("長い一行目", (10, 10, 240, 30)),
             line("長い二行目", (10, 35, 240, 55)),
             line("短い末行", (10, 60, 80, 80)),
             line("▼", (280, 60, 300, 80))]
    groups = group_ocr_lines(lines, rules=GroupingRules(reject_parallel=True))
    assert groups == [tuple(lines[:3]), (lines[3],)]
    # An independently recognized numeric field still establishes a column.
    lines[-1] = line("10", lines[-1].box)
    assert not any(lines[1] in parts and lines[2] in parts
                   for parts in group_ocr_lines(lines, rules=GroupingRules(reject_parallel=True)))


def test_separate_same_row_widgets_are_not_glued_across_a_character_wide_gap():
    lines = [line("文章を翻訳", (10, 10, 90, 30)), line("次の文章", (110, 10, 190, 30))]
    assert group_ocr_lines(lines) == [(lines[0],), (lines[1],)]


def test_manual_gap_and_optional_region_veto_never_force_a_join():
    lines = [line("一行目", (10, 10, 180, 30)), line("二行目", (10, 40, 180, 60))]
    assert len(group_ocr_lines(lines)) == 1
    assert len(group_ocr_lines(lines, manual_boxes=[(5, 34, 185, 36)])) == 2
    assert len(group_ocr_lines(lines, allow_merge=lambda a, b, same_row: False)) == 2
    distant = [lines[0], line("遠くの行", (10, 150, 180, 170))]
    assert len(group_ocr_lines(distant, allow_merge=lambda a, b, same_row: True)) == 2


def test_low_confidence_text_blocks_but_tiny_icons_and_conflicting_reads_stay_separate():
    lines = [line("一行目", (10, 10, 180, 30)), line("続き", (10, 40, 150, 60), .3),
             line("▼", (180, 40, 195, 60), .1)]
    groups = group_ocr_lines(lines)
    assert groups == [tuple(lines[:2]), (lines[2],)]
    assert min(p.confidence for p in groups[0]) == .3
    conflicting = [line("速度10上昇", (10, 10, 180, 30)),
                   line("速度20上昇", (12, 11, 182, 31))]
    assert len(group_ocr_lines(conflicting)) == 2
    # Adjacent inflated rows keep their own baselines, not one long visual row.
    thick = [line("一行目", (10, 10, 180, 50)), line("二行目", (10, 28, 180, 68))]
    assert paragraph_text(group_ocr_lines(thick)[0]) == "一行目\n二行目"


def test_empty_and_degenerate_boxes_are_retained_without_crashing():
    assert group_ocr_lines([]) == []
    lines = [line("", (0, 0, 0, 0)), line("文字", (20, 20, 40, 20))]
    assert {id(p) for parts in group_ocr_lines(lines) for p in parts} == {id(p) for p in lines}


def test_short_inline_mark_uses_glyph_baseline_without_absorbing_small_labels():
    from umaocr.ocr_grouping import reading_rows

    dash = line("——", (10, 19, 40, 29))
    text = line("本文", (42, 12, 180, 35))
    tail = line("続き", (10, 38, 180, 60))
    assert reading_rows([dash, text, tail]) == ((dash, text), (tail,))
    assert paragraph_text(group_ocr_lines([dash, text, tail])[0]) == "——本文\n続き"
    # A superscript or a small upright label is not a central horizontal mark.
    raised = line("注釈", (10, 10, 40, 20))
    upright = line("1", (10, 19, 18, 29))
    assert len(reading_rows([raised, text])) == 2
    assert len(reading_rows([upright, text])) == 2


def test_grouping_uses_only_ocr_boxes():
    lines = record_lines()
    items = group_lines(lines)
    assert [len(i.members) for i in items if any(member(p) for p in i.members)] == [1, 3, 1, 3, 1, 1, 1, 3]
    reverse = group_lines(list(reversed(lines)))
    assert [item.text for item in reverse] == [item.text for item in items]


def test_raw_groups_reach_translation_queue_without_a_model_or_image(tmp_path):
    (tmp_path / "config").mkdir()
    (tmp_path / "config/menu_ja_zh.json").write_text('{"entries": {}}', encoding="utf-8")
    engine = Engine(load_settings(), lambda event: None, root=tmp_path)
    engine.online = True
    try:
        assert engine.accept_ocr(engine.session, record_lines(), 0, 1)
        bodies = [row for row in engine.rows if row["box"][1] in (76, 223, 388, 511)]
        assert len(bodies) == 4
        assert all(row["key"] in engine.jobs for row in bodies)
        assert all(sum(job.text == row["text"] for job in engine.jobs.values()) == 1 for row in bodies)

    finally:
        engine.shutdown()
