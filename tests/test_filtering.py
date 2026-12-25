import json
import queue
import shutil
import time

import numpy as np
import pytest

from umaocr.core import ROOT, ChangeGate, Region, TextLine, load_settings, save_settings
from umaocr.engine import Engine
from umaocr.filtering import ignore_reason


@pytest.mark.parametrize(
    "text",
    [
        "123",
        "１２３",
        "01:23",
        "80%",
        "８０％",
        "Lv.5",
        "TRAINING",
        "ＳＴＡＲＴ",
        "!?",
        "・",
        "ー",
        "ﾞ",
        "あと01:23で回復",
        "残り時間00:05",
        "回復まで3分20秒",
        "全回復まで１：２３",
        "あと30秒",
        "00:05後に回復",
        "あと03:03",
        "あと1:21:54",
        "TPあと03:0313/100",
        "APあと03:0313/100",
        "RPあと1:21:54 0/5",
        "あと03:0313/100",
        "あと1:21:540/5",
        "ＴＰ あと０３：０３ １３／１００ ＋",
        "TP13/100あと03:03",
        "TPあと03:0313/100RPあと1:21:540/5",
    ],
)
def test_unneeded_text_is_filtered(text):
    assert ignore_reason(text, {}) is not None


@pytest.mark.parametrize(
    "text",
    [
        "体力",
        "育成",
        "トレーニング",
        "ﾄﾚｰﾆﾝｸﾞ",
        "スピードが10上がった",
        "スキルPtが100増えた",
        "効果時間は3秒",
        "持続時間3秒",
        "スピードは10上がらない",
        "あと3回",
        "回復量20",
        "残り体力が10以下",
        "効果が3秒間持続する",
        "TPが10回復するまであと03:03",
        "あと03:03でレースが始まる",
        "残り時間01:23でスピードが上がる",
    ],
)
def test_meaningful_japanese_is_preserved(text):
    assert ignore_reason(text, {}) is None


def test_filter_toggles_are_independent():
    assert ignore_reason("English", {"japanese_only": False}) is None
    assert ignore_reason("あと01:23で回復", {"ignore_timers": False}) is None
    assert ignore_reason("123", {"ignore_timers": False}) == "非日文"
    assert ignore_reason("あと01:23で回復", {"japanese_only": False}) == "倒计时"
    assert ignore_reason("01:23", {"japanese_only": False}) == "倒计时"
    assert ignore_reason("TPあと03:0313/100", {"ignore_timers": False}) is None


@pytest.fixture
def engine(tmp_path):
    (tmp_path / "config").mkdir()
    (tmp_path / "config/menu_ja_zh.json").write_text(
        '{"entries": {}, "version": 1}', encoding="utf-8"
    )
    config = load_settings()
    instance = Engine(config, lambda event: None, root=tmp_path)
    instance.online = True
    instance.set_region(Region("fake", (0, 0, 200, 100), (0, 0, 200, 100)))
    instance.set_running(True)
    yield instance
    instance.shutdown()


def scene(second=0):
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    frame[10:30, 10:90] = 255
    frame[60:80, 10:90] = 255 * (second % 2)
    return frame


def recognized(second=0, timer="00:{second:02}"):
    return [
        TextLine("文章を翻訳", 0.99, (10, 10, 90, 30)),
        TextLine(timer.format(second=second), 0.99, (10, 60, 90, 80)),
    ]


def feed(engine, now, frame, lines):
    engine.offer_frame(engine.session, frame, now)
    try:
        request = engine.frames.get_nowait()
    except queue.Empty:
        return None
    engine.accept_ocr(
        request.session,
        lines,
        request.detected_at,
        1,
        retry_failed=request.retry_failed,
    )
    return request


@pytest.mark.parametrize("timer", ["00:{second:02}", "TPあと03:{second:02}13/100", "RPあと1:21:{second:02}0/5"])
def test_minute_of_timer_changes_keeps_jobs_rows_and_versions(engine, timer):
    assert feed(engine, 0, scene(), recognized(timer=timer)) is not None
    version = engine.version
    rows = engine.rows
    jobs = dict(engine.jobs)
    updates = engine.metrics["rows_updates"]
    scans = []
    for tick in range(1, 601):
        now = tick / 10
        if feed(engine, now, scene(int(now)), recognized(int(now), timer)):
            scans.append(now)
        assert engine.version == version
        assert engine.rows is rows
        assert dict(engine.jobs) == jobs
    assert len(scans) <= 12, scans
    assert all(second - first >= 5 for first, second in zip(scans, scans[1:]))
    assert engine.metrics["rows_updates"] == updates
    assert len(engine.raw_lines) == 2 and len(engine.lines) == 1
    # A Japanese request already in flight is still associated with the current row.
    key, job = engine.jobs.popitem()
    text = job.text
    engine.inflight.add(key)
    feed(engine, 65, scene(65), recognized(65, timer))
    engine.complete_translation(key, text, result="翻译文字")
    assert engine.rows[0]["translated"] == "翻译文字"


def test_manual_mask_blocks_capture_triggers_and_rejects_intersecting_ocr(engine):
    engine.set_ignored_regions([(0, 50, 100, 95)])
    first = feed(engine, 0, scene(), recognized())
    assert np.all(first.frame[50:95, :100] == 127)
    for tick in range(1, 601):
        assert feed(engine, tick / 10, scene(tick), recognized(tick)) is None
    assert engine.filter_counts["manual_regions"] == 1
    assert len(engine.raw_lines) == 2 and len(engine.ignored_lines) == 0
    assert [line.text for line in engine.lines] == ["文章を翻訳"]
    changed = scene().copy()
    changed[10:30, 10:90] = 0
    new_lines = [TextLine("別の文章", 0.99, (10, 10, 90, 30))]
    assert feed(engine, 61, changed, new_lines) is None
    assert feed(engine, 61.3, changed, new_lines) is not None
    assert engine.rows[0]["text"] == "別の文章"


def test_japanese_replacing_ignored_number_is_recovered_within_five_seconds(engine):
    feed(engine, 0, scene(), recognized())
    replacement = [recognized()[0], TextLine("戻る", 0.99, (10, 60, 90, 80))]
    recovered = None
    for tick in range(1, 51):
        if feed(engine, tick / 10, scene(1), replacement):
            recovered = tick / 10
            break
    assert recovered is not None and recovered <= 5
    assert [line.text for line in engine.lines] == ["文章を翻訳", "戻る"]


def test_only_ignored_text_and_blank_results_never_rebuild_rows(engine):
    feed(engine, 0, scene(), [recognized()[1]])
    version, updates = engine.version, engine.metrics["rows_updates"]
    for second in range(1, 20):
        engine.accept_ocr(engine.session, [recognized(second)[1]], second, 1)
    engine.accept_ocr(engine.session, [], 20, 1)
    assert not engine.rows and not engine.jobs
    assert engine.version == version and engine.metrics["rows_updates"] == updates


def test_manual_refresh_retries_failed_rows_without_clearing_success(engine):
    lines = [recognized()[0], TextLine("次の文章", 0.99, (110, 10, 190, 30))]
    feed(engine, 0, scene(), lines)
    success, failure = [row["key"] for row in engine.rows]
    engine.jobs.clear()
    engine.complete_translation(success, lines[0].text, result="已有译文")
    engine.complete_translation(failure, lines[1].text, error="timeout")
    engine.accept_ocr(engine.session, lines, 1, 1)
    assert not engine.jobs
    rows = engine.rows
    version = engine.version
    engine.refresh()
    request = feed(engine, 2, scene(), lines)
    assert request.retry_failed
    assert engine.rows is rows and engine.version == version
    assert list(engine.jobs) == [failure]
    assert engine.rows[0]["translated"] == "已有译文"
    engine.complete_translation(failure, lines[1].text, result="补齐译文")
    assert engine.rows[1]["translated"] == "补齐译文"


def test_policy_changes_discard_old_ocr_and_late_excluded_translations(engine):
    feed(engine, 0, scene(), recognized())
    key = engine.rows[0]["key"]
    old_session = engine.session
    engine.set_ignored_regions([(0, 0, 100, 40)])
    engine.accept_ocr(old_session, recognized(), 1, 1)
    engine.complete_translation(key, "文章を翻訳", result="迟到的译文")
    assert not engine.rows
    feed(engine, 2, scene(), recognized())
    assert not engine.rows  # Number filtered, Japanese manually masked.
    engine.set_region(engine.region)
    assert engine.manual_boxes == []
    engine.set_ignored_regions([(0, 0, 100, 40)])
    engine.clear_region()
    assert engine.manual_boxes == [] and not engine.force and not engine.running


def test_filtered_timer_does_not_disturb_stability_or_large_page_ratio():
    gate = ChangeGate()
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    gate.observe(frame, 0, force=True)
    gate.ignored_boxes = [
        (0, 0, 200, 80)
    ]  # Most of the image, including a layout survey.
    gate.boxes = [(0, 85, 200, 100)]
    changed = frame.copy()
    changed[:80] = 255
    assert gate.observe(changed, 2) is None
    changed[90:96, 10:30] = 255
    assert gate.observe(changed, 2.1) is None
    animated = changed.copy()
    animated[:80] = 0
    assert gate.observe(animated, 2.4) == 2.1


def test_filter_preferences_and_local_pixel_masks_persist(tmp_path):
    (tmp_path / "config").mkdir()
    shutil.copyfile(
        ROOT / "config/development.yaml", tmp_path / "config/development.yaml"
    )
    settings = load_settings(tmp_path)
    settings["region"] = Region("fake", (0, 0, 3840, 2160), (100, 100, 900, 600))
    settings["ignored_regions"] = [(0, 0, 250, 80), (300, 100, 500, 200)]
    save_settings(settings, tmp_path)
    restored = load_settings(tmp_path)
    assert restored["ignored_regions"] == settings["ignored_regions"]
    path = tmp_path / "data/user-settings.json"
    assert "filtering" not in restored
    saved = json.loads(path.read_text(encoding="utf-8"))
    saved["ignored_regions"] = [[0, 0, 900, 800]]
    path.write_text(json.dumps(saved), encoding="utf-8")
    with pytest.raises(ValueError, match="忽略区域"):
        load_settings(tmp_path)


def test_japanese_sentence_numeric_change_has_distinct_cache_key(engine):
    first = TextLine("スピードが10上がった", 0.99, (10, 10, 190, 30))
    second = TextLine("スピードが20上がった", 0.99, first.box)
    engine.accept_ocr(engine.session, [first], time.monotonic(), 1)
    first_key = engine.rows[0]["key"]
    engine.complete_translation(first_key, first.text, result="速度提高了10")
    engine.accept_ocr(engine.session, [second], time.monotonic(), 1)
    assert engine.rows[0]["key"] != first_key
    assert not engine.rows[0]["translated"] and len(engine.jobs) > 0


@pytest.mark.parametrize("clock", ["00:30", "１：２３", "1:21:54"])
@pytest.mark.parametrize("same_row", [False, True])
def test_bare_clock_continuation_keeps_sentence_and_translation_value(
    engine, clock, same_row,
):
    first = TextLine("効果時間は", .99, (10, 10, 120, 30))
    box = (125, 10, 190, 30) if same_row else (10, 35, 120, 55)
    lines = [first, TextLine(clock, .99, box)]
    engine.accept_ocr(engine.session, lines, 0, 1)
    separator = "" if same_row else "\n"
    text = first.text + separator + clock
    assert [row["text"] for row in engine.rows] == [text]
    assert not engine.ignored_lines
    assert [job.text for job in engine.jobs.values()] == [text]
    # A changed time value must create a different translation request.
    old_key = engine.rows[0]["key"]
    engine.accept_ocr(engine.session, [first, TextLine("00:45", .99, box)], 1, 1)
    assert engine.rows[0]["key"] != old_key
    assert old_key not in engine.jobs


def test_standalone_and_split_countdowns_still_filter_after_grouping(engine):
    for lines in (
        [TextLine("00:30", .99, (10, 10, 120, 30))],
        [TextLine("残り時間", .99, (10, 10, 120, 30)),
         TextLine("00:30", .99, (10, 35, 120, 55))],
        [TextLine("00:30", .99, (10, 10, 120, 30)),
         TextLine("00:29", .99, (10, 35, 120, 55))],
    ):
        engine.accept_ocr(engine.session, lines, 0, 1)
        assert not engine.rows and not engine.jobs
        assert len(engine.ignored_lines) == len(lines)


def test_explicit_countdown_widget_does_not_join_adjacent_body(engine):
    lines = [TextLine("効果が上がる", .99, (10, 10, 120, 30)),
             TextLine("回復まで30秒", .99, (10, 35, 120, 55))]
    engine.accept_ocr(engine.session, lines, 0, 1)
    assert [row["text"] for row in engine.rows] == [lines[0].text]
    assert engine.ignored_lines == [lines[1]]


def test_clock_continuation_respects_manual_barrier_and_restores_merge(engine):
    lines = [TextLine("効果時間は", .99, (10, 10, 120, 30)),
             TextLine("00:30", .99, (10, 35, 120, 55))]
    engine.manual_boxes = [(5, 32, 125, 33)]
    engine.accept_ocr(engine.session, lines, 0, 1)
    assert [row["text"] for row in engine.rows] == [lines[0].text]
    assert engine.ignored_lines == [lines[1]]
    engine.manual_boxes = []
    engine.accept_ocr(engine.session, lines, 1, 1)
    assert [row["text"] for row in engine.rows] == ["効果時間は\n00:30"]
    assert not engine.ignored_lines


def test_timer_filtered_before_grouping_keeps_numeric_continuations(engine):
    lines = [TextLine("スピードが上がった", 0.99, (10, 10, 190, 30)),
             TextLine("10%", 0.99, (10, 35, 100, 50)),
             TextLine("TPあと03:0313/100", 0.99, (10, 60, 190, 80))]

    engine.accept_ocr(engine.session, lines, time.monotonic(), 1)
    assert len(engine.rows) == 1
    assert "10%" in engine.rows[0]["text"]
    assert ("TPあと" in engine.rows[0]["text"]) is False
    assert engine.gate.ignored_boxes == [lines[2].box]
    assert engine.raw_lines == lines
