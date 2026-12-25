"""Deterministic capture timestamps, real gate and queue, no translation service."""

import cv2
import numpy as np
import pytest

from umaocr.advance import AdvanceDetector, dialogue_panels
from umaocr.core import ROOT, Region, TextLine, load_settings
from umaocr.engine import Engine
from umaocr.grouping import compatible, group_lines

FIXTURES = ROOT / "tests/fixtures/game_text"


@pytest.fixture
def engine(tmp_path):
    (tmp_path / "config").mkdir()
    (tmp_path / "config/menu_ja_zh.json").write_text('{"entries":{}}', encoding="utf-8")
    config = load_settings()
    config["translation"].update(mode="general", backend="local")
    app = Engine(config, lambda event: None, root=tmp_path)
    app.online = True
    app.set_region(Region("fake", (0, 0, 800, 300), (0, 0, 800, 300)))
    app.set_running(True)
    yield app
    app.shutdown()


def feed(app, now, pixels, lines):
    app.offer_frame(app.session, pixels, now)
    if app.frames.empty():
        return None
    frame = app.frames.get_nowait()
    assert app.accept_ocr(
        frame.session,
        lines,
        frame.detected_at,
        1,
        sequence=frame.sequence,
        retry_failed=frame.retry_failed,
        request=frame,
    )
    return frame.reason


@pytest.mark.parametrize("wrap", [False, True])
def test_long_typing_only_final_reaches_queue(engine, wrap):
    image = np.zeros((160, 800, 3), np.uint8)
    assert engine.gate.advance is None
    assert feed(engine, 0, image, []) == "probe"
    text = "トレーナーさん今日は一緒に走りませんか"
    reasons = []
    for n in range(1, len(text) + 1):
        offset = 10 if wrap and n > 10 else 0
        x, y = 15 + (n - offset - 1) * 30, 20 if not offset else 60
        image[y : y + 26, x : x + 24] = 255
        lines = [TextLine(text[offset:n], 0.99, (15, y, x + 24, y + 26))]
        if offset:
            lines.insert(0, TextLine(text[:offset], 0.99, (15, 20, 309, 46)))
        now = n / 8
        reason = feed(engine, now, image, lines)
        if reason:
            reasons.append(reason)
        assert not engine.jobs and not engine.rows
    assert reasons and set(reasons) == {"probe"}
    assert feed(engine, now + 0.25, image, lines) is None
    assert feed(engine, now + 0.38, image, lines) == "change"
    assert [job.text.replace(chr(10), "") for job in engine.jobs.values()] == [text]
    assert feed(engine, now + 3, image, lines) is None


def test_same_anchor_prefix_can_wrap_without_matching_another_item():
    old = {"members": [{"box": (10, 10, 90, 34)}], "text": "今日は"}
    (item,) = group_lines(
        [
            TextLine("今日は一緒に", 0.99, (10, 10, 160, 34)),
            TextLine("走ろう", 0.99, (10, 42, 85, 66)),
        ]
    )
    assert compatible(item, old)
    assert not compatible(item, dict(old, text="明日は"))
    assert not compatible(item, dict(old, members=[{"box": (150, 10, 230, 34)}]))


def test_timeout_keeps_stable_menu_while_dialogue_grows(engine):
    image = np.zeros((160, 800, 3), np.uint8)
    menu = TextLine("調子を見る", 0.99, (8, 5, 120, 26))
    for n in range(15):
        x = 10 + n * 32
        image[100:128, x : x + 28] = 255
        feed(
            engine,
            n / 8,
            image,
            [menu, TextLine("あ" * (n + 1), 0.99, (10, 100, x + 28, 128))],
        )
    assert [j.text for j in engine.jobs.values()] == [menu.text]
    engine.refresh()
    assert (
        feed(engine, 2, image, [menu, TextLine("未完成", 0.99, (10, 100, 150, 128))])
        == "manual"
    )
    assert {j.text for j in engine.jobs.values()} == {menu.text, "未完成"}


def test_only_game_mode_shortcuts_body_on_marker(engine):
    image = cv2.imread(str(FIXTURES / "dialogue.png"))[:, :, ::-1].copy()
    text = TextLine("以前、ある少女を救ったことがありまして、", 0.99, (28, 50, 448, 76))
    assert feed(engine, 0, image, [text]) == "probe"
    assert not engine.jobs
    engine.update_translation("umamusume")
    engine.set_running(True)
    other = TextLine("別の文章", 0.99, (20, 1, 120, 24))
    assert feed(engine, 1, image, [text, other]) == "advance"
    assert [j.text for j in engine.jobs.values()] == [text.text]
    assert feed(engine, 1.1, image, [text, other]) is None
    assert feed(engine, 1.4, image, [text, other]) == "change"
    assert {j.text for j in engine.jobs.values()} == {text.text, other.text}
    engine.update_translation("general")
    assert engine.gate.advance is None


def test_real_marker_rises_immediately_and_blink_does_not_repeat():
    for path in FIXTURES.glob("*.png"):
        frame = cv2.imread(str(path))[:, :, ::-1].copy()
        panels = dialogue_panels(frame)
        if not path.name.startswith("dialogue"):
            assert not any(panel.complete for panel in panels)
            continue
        (panel,) = panels
        assert panel.complete
        left, top, right, bottom = panel.body
        incomplete = frame.copy()
        incomplete[
            bottom - (bottom - top) // 4 : bottom,
            right - (right - left) // 5 : right - 5,
        ] = 255
        tracker = AdvanceDetector()
        assert tracker.observe(incomplete, 0, True) is None
        assert tracker.observe(frame, 0.06, True) == panel.body
        assert tracker.observe(incomplete, 0.12, True) is None
        assert tracker.observe(frame, 0.18, True) is None


def test_no_repeated_final_scan_while_ocr_is_busy(engine):
    image = np.zeros((120, 360, 3), np.uint8)
    line = TextLine("新しい話", 0.99, (15, 10, 130, 38))
    assert feed(engine, 0, image, [line]) == "probe"
    engine.offer_frame(engine.session, image, 0.4)
    final = engine.frames.get_nowait()
    for t in (0.5, 0.6, 0.9):
        engine.offer_frame(engine.session, image, t)
    assert engine.frames.empty()
    assert engine.accept_ocr(
        final.session,
        [line],
        final.detected_at,
        1,
        sequence=final.sequence,
        request=final,
    )
    assert [j.text for j in engine.jobs.values()] == [line.text]


def test_short_pause_and_new_digit_are_not_an_exact_repeat(engine):
    image = np.zeros((120, 360, 3), np.uint8)
    first = TextLine("体力が10回復", 0.99, (15, 10, 180, 38))
    second = TextLine("体力が11回復", 0.99, first.box)
    assert feed(engine, 0, image, [first]) == "probe"
    for n in range(1, 10):
        image[10:38, 50:80] = 255 if n % 2 else 0
        feed(engine, n / 8, image, [second])
    assert not engine.jobs
    assert feed(engine, 1.35, image, [second]) is None
    assert feed(engine, 1.51, image, [second]) == "change"
    assert [j.text for j in engine.jobs.values()] == [second.text]


def test_uncertain_read_does_not_pin_an_incorrect_name(engine):
    image = np.zeros((120, 360, 3), np.uint8)
    box = (15, 10, 180, 38)
    for n in range(10):
        image[10:38, 50:80] = 255 if n % 2 else 0
        name = TextLine("バンプーメモリー", 0.86, box)
        feed(engine, n / 8, image, [name])
    assert not engine.jobs
    final = TextLine("バンブーメモリー", 0.96, box)
    assert feed(engine, 1.51, image, [final]) == "change"
    assert [j.text for j in engine.jobs.values()] == [final.text]


def test_balanced_confidence_static_followups_are_bounded_and_per_line(engine):
    image = np.full((300, 800, 3), 220, np.uint8)
    lines = [TextLine("今日は晴れ", .97, (10, 20, 160, 45)),
             TextLine("一緒に行こう", .60, (10, 52, 160, 77), retry_supported=True),
             TextLine("独立項目", .96, (500, 160, 630, 190))]
    engine.refresh()
    assert feed(engine, 1, image, lines) == "manual"
    assert engine.rows[0]["low_confidence"]
    assert engine.rows[0]["phase"] == "正在复核识别" and not engine.rows[0]["error"]
    assert len(engine.jobs) == 1
    other = engine.rows[1]
    assert feed(engine, 1.1, image, lines) is None
    assert feed(engine, 1.4, image, lines) == "confidence"
    assert len(engine.jobs) == 1
    assert feed(engine, 1.8, image, lines) == "confidence"
    assert len(engine.jobs) == 2 and engine.rows[1] is other
    assert not engine.rows[0]["low_confidence"]
    assert engine.rows[0]["confidence"] == .6
    assert feed(engine, 3, image, lines) is None


def test_static_followups_do_not_loop_on_changing_or_critical_reads(engine):
    image = np.full((300, 800, 3), 220, np.uint8)
    engine.refresh()
    for index, text in enumerate(("会話です", "会話でした", "会話ですね")):
        lines = [TextLine(text, .60, (10, 20, 160, 45), retry_supported=True)]
        assert feed(engine, 1 + index * .4, image, lines)
    assert feed(engine, 3, image, lines) is None
    assert not engine.jobs
    engine.refresh()
    lines = [TextLine("体力10回復", .61, (10, 20, 160, 45), retry_supported=True)]
    assert feed(engine, 4, image, lines) == "manual"
    assert feed(engine, 5, image, lines) is None
    assert not engine.jobs


def test_icon_filter_respects_saved_manual_translation(engine):
    frame = np.random.default_rng(4).integers(0, 256, (300, 800, 3), dtype=np.uint8)
    lines = [TextLine("茶", .21, (50, 50, 90, 90))]
    engine.refresh()
    feed(engine, 1, frame, lines)
    assert not engine.rows and engine.ignored_lines == lines
    engine.accept_ocr(engine.session, lines, 2, 1)
    engine.correct("茶", "茶水")
    engine.refresh()
    feed(engine, 3, frame, lines)
    assert engine.rows[0]["translated"] == "茶水"


@pytest.fixture(params=["dialogue-groove", "dialogue-vodka"])
def completed(engine, request):
    image = cv2.imread(str(FIXTURES / (request.param + ".png")))[:, :, ::-1].copy()
    if request.param == "dialogue-groove":
        lines = [TextLine("……施設の老朽化により床が", .98, (78, 121, 381, 145)),
                 TextLine("傷んでいると報告がありまして。", .99, (78, 157, 413, 180))]
    else:
        lines = [TextLine("うぉぉ～~～！", .776, (69, 70, 229, 98)),
                 TextLine("そのバーテンダーさんがシャカシャカやる", .997, (68, 107, 512, 133)),
                 TextLine("ヤツ、何度見てもカッケーっす！！", .988, (71, 145, 436, 167))]
    engine.update_translation("umamusume")
    engine.set_running(True)
    assert feed(engine, 0, image, lines) == "advance"
    row, = engine.rows
    engine.complete_translation(row["key"], row["text"], result="测试对白")
    assert row["dialogue_locked"] and row["translated"]
    return image, lines, row


def test_completed_body_ignores_translucent_motion_and_triangle_blink(engine, completed):
    image, lines, row = completed
    x, y, r, b = engine.gate.advance.locked.panel.body
    for i in range(1, 48):
        moving = image.copy()
        strip = moving[y:b, x + i * 5:x + i * 5 + 56]
        strip[strip.min(axis=2) > 185] = (207, 209, 216)
        if i % 2:
            moving[b - 17:b + 12, r - 100:r - 25] = 245
        assert feed(engine, i / 16, moving, lines) is None
        assert engine.rows[0] is row and row["translated"] == "测试对白"


def test_dialogue_miss_rechecks_once_and_keeps_unrelated_changes(engine, completed):
    image, lines, row = completed
    menu = TextLine("メニュー", .98, (2, 1, 45, 12))
    # A survey can find a change outside the locked dialogue.
    other = image.copy()
    other[1:12, 2:45] = 255
    assert feed(engine, 2.1, other, [menu]) is None
    assert feed(engine, 2.3, other, [menu]) == "change"
    assert engine.rows[-1] is row and row["translated"] == "测试对白"
    assert any(job.text == menu.text for job in engine.jobs.values())
    assert feed(engine, 2.45, other, [menu]) is None
    assert feed(engine, 2.6, other, [menu, *lines]) == "dialogue_review"
    assert engine.rows[-1] is row and engine.gate.advance.locked.review_due is None
    assert feed(engine, 3, other, []) is None


def test_dialogue_repeated_miss_expires_without_removing_menu(engine, completed):
    image, _, row = completed
    menu = TextLine("メニュー", .98, (2, 1, 45, 12))
    other = image.copy()
    other[1:12, 2:45] = 255
    feed(engine, 2.1, other, [menu])
    feed(engine, 2.3, other, [menu])
    assert row in engine.rows
    assert feed(engine, 2.6, other, [menu]) == "dialogue_review"
    assert [r["text"] for r in engine.rows] == [menu.text]
    assert engine.gate.advance.locked is None


@pytest.mark.parametrize("clear", [True, False])
def test_page_or_small_ink_change_withdraws_immediately(engine, completed, clear):
    image, lines, row = completed
    next_frame = image.copy()
    if clear:
        next_frame[:] = 0
    else:
        x, y, _, _ = lines[0].box
        next_frame[y+4:y+11, x+50:x+57] = (121, 64, 22)
    previous = engine.ocr_sequence
    engine.offer_frame(engine.session, next_frame, .1)
    assert not engine.rows and engine.gate.advance.locked is None
    assert not engine.accept_ocr(engine.session, lines, 0, 1, sequence=previous)


def test_equivalent_punctuation_and_jitter_preserve_exact_source(engine, completed):
    image, lines, row = completed
    from dataclasses import replace

    variant = [replace(line, text=line.text.replace("～", "~").replace("。", "."),
                       box=tuple(x + 1 for x in line.box)) for line in lines]
    other = image.copy()
    other[1:12, 2:45] = 255
    feed(engine, 2.1, other, variant)
    feed(engine, 2.3, other, variant)
    assert engine.rows[0] is row and row["box"][0] == min(line.box[0] for line in lines)
    assert row["text"] == "\n".join(line.text for line in lines)
    assert engine.gate.advance.locked.review_due is None


def test_partial_first_read_and_manual_refresh_do_not_pin_old_dialogue(engine, completed):
    image, lines, _ = completed
    engine.refresh()
    assert feed(engine, .1, image, lines[:1]) == "manual"
    assert engine.gate.advance.locked is None
    assert [r["text"] for r in engine.rows] == [lines[0].text]
    engine.refresh()
    assert feed(engine, .2, image, []) == "manual"
    assert not engine.rows


def test_new_speaker_releases_body_while_outside_menu_job_survives(engine, completed):
    image, lines, row = completed
    menu = TextLine("メニュー", .98, (2, 1, 45, 12))
    other = image.copy()
    other[1:12, 2:45] = 255
    feed(engine, 2.1, other, [menu, *lines])
    feed(engine, 2.3, other, [menu, *lines])
    x, y, r, b = engine.gate.advance.locked.panel.header
    other[y:b, x:r] = (110, 215, 10)
    engine.offer_frame(engine.session, other, 2.4)
    assert row not in engine.rows
    assert [job.text for job in engine.jobs.values()] == [menu.text]


def test_badge_corners_and_compressed_text_edges_do_not_release_dialogue(engine, completed):
    frame, lines, row = completed
    panel = engine.gate.advance.locked.panel
    x, y, r, b = panel.header
    for tick in range(1, 12):
        sample = frame.copy()
        badge = sample[y:b, x:r]
        # Moving scenery outside the rounded corners and threshold jitter on white ink.
        badge[:5, :20] = 255 if tick % 2 else 0
        badge[badge.min(axis=2) >= 225] = (221, 231, 218)
        left, top, right, bottom = lines[0].box
        text = sample[top:bottom, left:right]
        ink = cv2.inRange(text, (104, 48, 6), (145, 86, 46))
        edge = cv2.subtract(ink, cv2.erode(ink, np.ones((3, 3), np.uint8)))
        text[edge > 0] = (153, 115, 104)
        assert feed(engine, tick * .2, sample, lines) is None
        assert engine.rows[0] is row and row["translated"] == "测试对白"
    # A genuine letter change inside a still-green badge must release it.
    sample = frame.copy()
    sample[y+12:y+23, x+30:x+39] = 255
    engine.offer_frame(engine.session, sample, 2.5)
    assert not engine.rows


def test_skip_symbol_uses_shape_not_ocr_spelling():
    from umaocr.grouping import TextItem
    from umaocr.ocr_confidence import icon_noise

    pixels = np.full((32, 36, 3), 255, np.uint8)
    for left in (4, 14):
        cv2.fillConvexPoly(pixels, np.array([(left, 4), (left+10, 16), (left, 27)]),
                           (121, 64, 22))
    pixels[4:28, 24:31] = (121, 64, 22)
    item = TextItem((TextLine("川", .45, (0, 0, 36, 32)),))
    assert icon_noise(item, pixels)
    pixels[:] = 255
    for left in (4, 14, 24):
        pixels[4:28, left:left+4] = (121, 64, 22)
    assert not icon_noise(item, pixels)


def test_locked_speaker_does_not_extend_into_moving_scene(engine, completed):
    frame, lines, row = completed
    x, y, right, bottom = engine.gate.advance.locked.panel.header
    engine.gate.boxes.append((x + 32, y + 5, right - 30, bottom - 5))
    moved = frame.copy()
    moved[y+8:y+18, right+6:right+22] = 0
    assert feed(engine, .2, moved, lines) is None
    assert feed(engine, .5, moved, lines) is None
    # The periodic survey can still discover new UI outside the badge.
    assert feed(engine, 2.1, moved, lines) is None
    assert feed(engine, 2.4, moved, lines) == "change"
    assert engine.rows[0] is row


def home_scene(*, slant=13, scale=1):
    """Simulate a badge-free, three-line bubble over a moving home background."""
    frame = np.full((260, 430, 3), (88, 81, 135), np.uint8)
    outline = np.array([[60, 80], [364, 80], [364-slant, 176], [60-slant, 176]])
    cv2.fillConvexPoly(frame, outline, (227, 222, 229))
    cv2.polylines(frame, [outline], True, (255, 255, 255), 2)
    for y in (99, 121, 143):
        for x in range(76, 325, 16):
            frame[y:y+14, x:x+10] = (121, 64, 22)
    return cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)


@pytest.mark.parametrize("scale", [1, 1.5, 2])
def test_home_bubble_requires_slanted_rims_and_stable_ink(scale):
    from umaocr.home_dialogue import home_body

    image = home_scene(scale=scale)
    body = home_body(image)
    assert body is not None
    assert home_body(home_scene(slant=0, scale=scale)) is None
    tracker = AdvanceDetector()
    assert tracker.observe(image, 0, True) is None
    image[int(100*scale):int(107*scale), int(90*scale):int(96*scale)] = 245
    assert tracker.observe(image, .18, True) is None
    assert tracker.observe(image, .26, True) is None
    assert tracker.observe(image, .4, False) == body
    assert tracker.observe(image, .8, True) is None


def test_home_does_not_lock_skill_menus_or_story_bubbles():
    from umaocr.home_dialogue import home_body

    for path in FIXTURES.glob("*.png"):
        image = cv2.imread(str(path))[:, :, ::-1].copy()
        assert home_body(image) is None, path.name


def test_home_retains_unchanged_ink_across_ocr_variants_and_releases_on_new_text(engine):
    engine.update_translation("umamusume")
    engine.set_running(True)
    frame = home_scene()
    lines = [TextLine(text, .96, (74, y-1, 328, y+16))
             for y, text in zip((99, 121, 143), ("お知らせです。", "ウェイ、", "1度目は？"))]
    assert feed(engine, 0, frame, lines) == "probe"
    assert feed(engine, .25, frame, lines) == "advance"
    row, = engine.rows
    assert row["dialogue_locked"]
    engine.complete_translation(row["key"], row["text"], result="测试对白")
    variant = [lines[0], TextLine("ウエイ", .94, lines[1].box), lines[2]]
    for t in (2.1, 4.2):
        frame[:25, :30] = 245 if t < 3 else 0
        assert feed(engine, t, frame, variant) is None
        assert feed(engine, t+.2, frame, variant) == "change"
        assert engine.rows[0] is row and row["translated"] == "测试对白"
    frame[145:153, 77:84] = 230
    engine.offer_frame(engine.session, frame, 4.5)
    assert not engine.rows
    assert feed(engine, 4.75, frame, lines) == "advance"
    engine.offer_frame(engine.session, np.zeros_like(frame), 4.8)
    assert not engine.rows
