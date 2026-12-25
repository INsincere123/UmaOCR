import threading
import time

import pytest

from umaocr.core import (
    Region,
    TextLine,
    load_settings,
)
from umaocr.engine import Engine
from umaocr.grouping import group_lines


def line(text, box, score=0.99):
    return TextLine(text, score, box)


def grouped_lines():
    return [
        line("スピードが10上がった", (30, 25, 330, 55)),
        line("スキルPt +100", (30, 65, 230, 95)),
        line("体力が回復した", (30, 145, 300, 175)),
        line("もう一度挑戦する", (30, 185, 330, 215)),
    ]


def test_multiline_buttons_are_grouped_but_adjacent_buttons_are_separate():
    items = group_lines(grouped_lines())
    assert len(items) == 2
    assert items[0].text == "スピードが10上がった\nスキルPt +100"
    assert items[0].box == (30, 25, 330, 95)


@pytest.fixture
def engine(tmp_path):
    (tmp_path / "config").mkdir()
    (tmp_path / "config/menu_ja_zh.json").write_text(
        '{"entries": {}}', encoding="utf-8"
    )
    instance = Engine(load_settings(), lambda event: None, root=tmp_path)
    instance.online = True
    yield instance
    instance.shutdown()


def accept(engine, lines=None, **options):
    return engine.accept_ocr(
        engine.session,
        grouped_lines() if lines is None else lines,
        time.monotonic(),
        1,
        **options,
    )


def test_grouping_precedes_language_filter_and_keeps_ascii_continuation(engine):
    lines = [
        line("スキルを獲得", (30, 25, 250, 55)),
        line("Pt +100", (30, 65, 230, 95)),
        line("123", (30, 145, 250, 175)),
    ]
    accept(engine, lines)
    assert len(engine.rows) == 1
    assert engine.rows[0]["text"] == "スキルを獲得\nPt +100"
    assert len(engine.ignored_lines) == 1
    assert len(engine.raw_lines) == 3


@pytest.mark.parametrize("text", ["Continue", "안녕하세요", "Привет", "こんにちは"])
def test_general_accepts_recognized_text_without_japanese_requirement(engine, text):
    engine.update_translation("general")
    accept(engine, [line(text, (30, 25, 250, 55))])
    assert [row["text"] for row in engine.rows] == [text]


@pytest.mark.parametrize("text", ["00:30", "123", "！？", "ー"])
def test_general_still_ignores_non_text(engine, text):
    engine.update_translation("general")
    accept(engine, [line(text, (30, 25, 250, 55))])
    assert not engine.rows


def test_manual_exclusion_is_before_grouping_and_low_member_blocks_model(engine):
    lines = grouped_lines()
    lines[1] = line(lines[1].text, lines[1].box, 0.1)
    accept(engine, lines)
    assert engine.rows[0]["source"] == "待确认"
    assert engine.rows[0]["key"] not in engine.jobs
    engine.manual_boxes = [(20, 60, 350, 100)]
    accept(engine, lines)
    assert engine.rows[0]["text"] == lines[0].text
    assert len(engine.rows[0]["members"]) == 1


def test_one_item_changes_without_canceling_other_inflight_or_rebuilding_translation(
    engine,
):
    accept(engine)
    first, second = engine.rows
    old_second_id, old_second_version = second["id"], second["text_version"]
    second_job = engine.jobs.pop(second["key"])
    engine.inflight.add(second["key"])
    changed = grouped_lines()
    changed[0] = line("スピードが20上がった", changed[0].box)
    accept(engine, changed)
    assert engine.rows[0]["id"] == first["id"]
    assert engine.rows[0]["text_version"] == first["text_version"] + 1
    assert engine.rows[1] is second
    assert (second["id"], second["text_version"]) == (old_second_id, old_second_version)
    engine.complete_translation(
        second["key"],
        second["text"],
        result="体力恢复，再次挑战",
        context=second_job.context,
        policy_generation=second_job.policy_generation,
        request_session=second_job.session,
        page_generation=second_job.page_generation,
    )
    assert second["translated"] == "体力恢复，再次挑战"
    assert first["key"] not in engine.jobs


def test_split_merge_and_page_change_create_new_ids_and_multiline_keys(engine):
    accept(engine)
    old_ids = {row["id"] for row in engine.rows}
    old_key = engine.rows[0]["key"]
    assert old_key != engine._translation_key(engine.rows[0]["text"])
    split = [line(part.text, (30, i*80, 300, i*80+30)) for i, part in enumerate(grouped_lines())]
    accept(engine, split)
    assert len(engine.rows) == 4
    assert not old_ids.intersection(row["id"] for row in engine.rows)
    ids = {row["id"] for row in engine.rows}
    accept(engine, page_changed=True)
    assert not ids.intersection(row["id"] for row in engine.rows)


@pytest.mark.parametrize("evict", [False, True])
def test_late_single_result_cannot_replace_newer_cache(engine, evict):
    engine.set_region(Region("test", (0, 0, 640, 260), (0, 0, 640, 260)))
    accept(engine)
    key, old = engine.jobs.popitem(last=False)
    engine.refresh()
    accept(engine, retry_failed=True)
    current = engine.jobs.pop(key)
    for job, result in ((current, "新的翻译"), (old, "旧的翻译")):
        if job is current:
            engine.inflight_requests[key] = job.request_id
        elif evict:
            engine.cache.memory.clear()
        engine.complete_translation(
            key, job.text, result=result, context=job.context, request_session=job.session,
            page_generation=job.page_generation, request_id=job.request_id,
            write_generation=job.write_generation,
        )
    assert engine.rows[0]["translated"] == "新的翻译"
    assert engine.cache.lookup(old.text, key)[0] == "新的翻译"
    engine.cache.memory.clear()
    assert engine.cache.lookup(old.text, key)[0] == "新的翻译"


def test_movement_publishes_accumulated_offset_without_retranslation(engine):
    events = []
    engine.emit = events.append

    def move(y):
        accept(engine, [line("新しい文章", (10, y, 210, y + 30))])

    move(0)
    key, job = engine.jobs.popitem()
    engine.complete_translation(key, job.text, result="新的文章")
    events.clear()
    version = engine.version
    move(1)
    assert not any(event["type"] == "rows" for event in events)
    for y in range(2, 41):
        move(y)
    latest = [event for event in events if event["type"] == "rows"][-1]["rows"][0]
    assert 38 <= latest["box"][1] <= 40
    assert latest["translated"] == "新的文章"
    assert engine.version == version and not engine.jobs


def test_refresh_waits_for_ocr_then_retries_failure_even_if_neighbor_changes(engine):
    engine.set_region(Region("test", (0, 0, 640, 260), (0, 0, 640, 260)))
    accept(engine)
    key, failed = engine.jobs.popitem(last=False)
    engine.complete_translation(key, failed.text, error="timeout")
    engine.refresh()
    engine._refresh_jobs()
    assert not engine.jobs
    changed = grouped_lines()
    changed[-1] = line("別の挑戦をする", changed[-1].box)
    accept(engine, changed, retry_failed=True)
    assert key in engine.jobs and not engine.rows[0]["error"]
    assert len(engine.jobs) == 2


def test_unrelated_item_change_does_not_retry_an_existing_failure(engine):
    accept(engine)
    key, job = engine.jobs.popitem(last=False)
    engine.complete_translation(key, job.text, error="timeout")
    changed = grouped_lines()
    changed[-1] = line("別の挑戦をする", changed[-1].box)
    accept(engine, changed)
    assert key not in engine.jobs


@pytest.mark.parametrize("refresh", [False, True])
def test_actual_blocked_worker_finishes_unchanged_item_after_another_changes(
    engine, refresh
):
    started, release = threading.Event(), threading.Event()
    calls = []

    class Translator:
        def __init__(self, config, timeout):
            pass

        def connect(self):
            return "digest"

        def translate(self, text):
            calls.append(text)
            if "体力" in text:
                started.set()
                assert release.wait(3)
            return "体力恢复 再次挑战" if "体力" in text else "速度 技能点"

        def close(self):
            pass

    engine.translator_factory = Translator
    worker = threading.Thread(target=engine._translation_loop, daemon=True)
    engine.threads.append(worker)
    worker.start()
    engine.request_model("load")
    deadline = time.monotonic() + 2
    while engine.digest != "digest" and time.monotonic() < deadline:
        time.sleep(0.01)
    engine.set_region(Region("test", (0, 0, 640, 260), (0, 0, 640, 260)))
    accept(engine)
    second = engine.rows[1]
    assert started.wait(2)
    try:
        if refresh:
            engine.refresh()
            accept(engine, retry_failed=True)
        else:
            changed = grouped_lines()
            changed[0] = line("スピードが20上がった", changed[0].box)
            accept(engine, changed)
        release.set()
        deadline = time.monotonic() + 2
        while not second["translated"] and time.monotonic() < deadline:
            time.sleep(0.01)
        assert second["translated"] == "体力恢复 再次挑战"
        assert sum("体力" in text for text in calls) == 1
    finally:
        release.set()


def test_background_major_change_without_text_change_preserves_pending_items(engine):
    accept(engine)
    rows, generation, jobs = engine.rows, engine.page_generation, dict(engine.jobs)
    accept(engine)
    assert engine.rows is rows and engine.page_generation == generation
    assert dict(engine.jobs) == jobs
    changed = grouped_lines()
    changed[0] = line("スピードが20上がった", changed[0].box)
    accept(engine, changed)
    assert engine.page_generation == generation


def test_stale_selected_item_cannot_save_a_correction_to_new_content(engine):
    accept(engine)
    old = dict(engine.rows[0])
    changed = grouped_lines()
    changed[0] = line("スピードが20上がった", changed[0].box)
    accept(engine, changed)
    with pytest.raises(RuntimeError, match="条目已变化"):
        engine.correct(
            old["text"],
            "旧编辑内容",
            item_id=old["id"],
            text_version=old["text_version"],
        )
    assert (
        engine.cache.connection.execute("SELECT count(*) FROM corrections").fetchone()[
            0
        ]
        == 0
    )


def test_explicit_old_page_completion_can_cache_but_not_update_new_items(engine):
    accept(engine)
    key, job = engine.jobs.popitem(last=False)
    accept(engine, page_changed=True)
    engine.complete_translation(
        key,
        job.text,
        result="速度提高，技能点增加",
        context=job.context,
        policy_generation=job.policy_generation,
        request_session=job.session,
        page_generation=job.page_generation,
    )
    assert not engine.rows[0]["translated"]
    assert engine.cache.lookup(job.text, key)[0] == "速度提高，技能点增加"


def test_manual_ignore_gap_is_not_bridged_by_a_group():
    items = group_lines(
        grouped_lines(), manual_boxes=[(20, 57, 350, 62)]
    )
    assert len(items) == 3


def test_low_confidence_manual_correction_survives_an_identical_ocr_scan(engine):
    lines = grouped_lines()
    lines[0] = line(lines[0].text, lines[0].box, 0.1)
    accept(engine, lines)
    target = engine.rows[0]
    engine.correct(target["text"], "已人工确认")
    accept(engine, lines)
    assert engine.rows[0] is target and target["source"] == "人工修正"
    assert target["translated"] == "已人工确认"


def test_ruby_only_affects_coverage_not_translation_or_confidence(engine):
    # Offline OCR from dialogue-ruby.png, including a misread second annotation.
    body = [
        line("ええ……そうですよ？ これまで通りでは", (63, 111, 506, 137)),
        line("いけません。貴方が蹄鉄の替えを忘れても、", (63, 147, 512, 169)),
        line("私は貸せないんですから。", (63, 184, 328, 206)),
    ]
    notes = [line("あなた", (209, 136, 242, 151)), line("でいてっ", (275, 139, 314, 150), .66)]
    assert accept(engine, [*notes, *body])
    row, = engine.rows
    job, = engine.jobs.values()
    assert job.text == row["text"] == "\n".join(part.text for part in body)
    assert row["confidence"] == .99
    assert row["ruby_boxes"] == tuple(note.box for note in notes)
    assert len(row["members"]) == 3
    version = engine.version
    assert accept(engine, body)
    assert engine.version == version and list(engine.jobs.values()) == [job]
    assert not engine.rows[0]["ruby_boxes"]


def test_single_line_ruby_preserves_neighbors_and_manual_barrier():
    base = line("明日は晴れる", (10, 30, 130, 50))
    reading = line("あした", (12, 19, 46, 29))
    item, = group_lines([base, reading])
    assert item.box == (10, 19, 130, 50) and item.members == (base,)
    assert len(group_lines([base, reading], manual_boxes=[(10, 29, 50, 30)])) == 2
    for label in [line("あと", (12, 5, 46, 15)), line("123", reading.box),
                  line("あした", (12, 34, 46, 44)), line("見出し", reading.box)]:
        assert any(label in item.members for item in group_lines([base, label]))


def test_score_hysteresis_only_holds_matching_text_and_position(engine):
    box = (12, 10, 180, 34)
    accept(engine, [line("昨日の話", box, .68)])
    row, = engine.rows
    engine.complete_translation(row["key"], row["text"], result="昨天的事")
    accept(engine, [line("昨日の話", box, .63)])
    assert engine.rows[0] is row and row["translated"] == "昨天的事"
    accept(engine, [line("昨日の話", box, .62)], page_changed=True)
    assert engine.rows[0]["low_confidence"]
    accept(engine, [line("昨日の話", box, .98)])
    accept(engine, [line("明日の話", box, .62)])
    assert engine.rows[0]["low_confidence"] and not engine.rows[0]["translated"]
    accept(engine, [])
    assert not engine.rows
