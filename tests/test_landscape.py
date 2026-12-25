"""Landscape scheduling tests with generated pixels and offline engine state."""

from dataclasses import replace

import numpy as np
import pytest

from umaocr.core import FrameRequest, Region, TextLine, load_settings
from umaocr.engine import Engine
from umaocr.landscape import FrameSlots, locate_divider


def scene():
    frame = np.full((360, 640, 3), 245, np.uint8)
    frame[:, :285] = (35, 90, 120)
    frame[60:100, 320:530] = 60
    return frame


@pytest.fixture
def engine(tmp_path):
    (tmp_path / "config").mkdir()
    (tmp_path / "config/menu_ja_zh.json").write_text(
        '{"entries": {}}', encoding="utf-8"
    )
    config = load_settings()
    config["translation"]["mode"] = "umamusume"
    app = Engine(config, lambda event: None, root=tmp_path)
    app.config["window_binding"]["screen_divider_ratio"] = 285 / 640
    app.online = True
    try:
        yield app
    finally:
        app.shutdown()


def deliver(app, request, text):
    return app.accept_ocr(
        request.session,
        [TextLine(text, 0.99, (20, 30, 140, 60))],
        request.detected_at,
        1,
        sequence=request.sequence,
        request=request,
        retry_failed=request.retry_failed,
        capture_version=request.capture_version,
    )


def test_refresh_waits_for_each_side_before_scheduling(engine):
    engine.set_region(Region("test", (0, 0, 640, 360), (0, 0, 640, 360)))
    engine.offer_frame(engine.session, scene(), 1)
    assert deliver(engine, engine.frames.get_nowait(), "左側の本文")
    assert deliver(engine, engine.frames.get_nowait(), "古い右側")
    engine.refresh()
    engine.offer_frame(engine.session, scene(), 2)
    assert deliver(engine, engine.frames.get_nowait(), "左側の本文")
    engine._refresh_jobs()
    assert [job.text for job in engine.jobs.values()] == ["左側の本文"]
    assert deliver(engine, engine.frames.get_nowait(), "新しい右側")
    assert {job.text for job in engine.jobs.values()} == {"左側の本文", "新しい右側"}


def test_divider_uses_local_pixels_with_asymmetric_roi_and_no_rail():
    frame = scene()
    assert locate_divider(frame) == 285
    assert locate_divider(frame[:, :540]) == 285
    assert locate_divider(frame[:, 110:550]) == 175
    assert locate_divider(frame[:, 110:440], (80, 40, 720, 400)) == 175
    assert locate_divider(frame[:, :285]) is None
    assert locate_divider(frame[:, 285:]) is None
    assert locate_divider(frame, (0, 0, 500, 900)) is None
    assert locate_divider(frame[:, :350]) is None
    frame[:, 285:] = 245
    assert locate_divider(frame) is None


def test_ocr_slots_prefer_left_and_replace_only_same_side():
    slots = FrameSlots()
    request = FrameRequest(1, scene(), 1, divider=285)
    slots.submit(replace(request, right=True))
    slots.submit(request)
    slots.submit(replace(request, sequence=2))
    assert slots.qsize() == 2
    assert slots.get_nowait().sequence == 2
    assert slots.get_nowait().right
    assert slots.empty()


def test_side_results_survive_other_side_and_use_global_coordinates(engine):
    frame = scene()
    engine.offer_frame(engine.session, frame, 1)
    left, right = engine.frames.get_nowait(), engine.frames.get_nowait()
    assert not left.right and right.right
    assert left.pixels.shape[1] == 285 and right.pixels.shape[1] == 355
    assert deliver(engine, left, "左側の本文")
    first = engine.rows[0]
    assert first["text"] == "左側の本文"
    assert deliver(engine, right, "右側の情報")
    second = engine.rows[1]
    assert second["box"] == (305, 30, 425, 60)
    assert engine.panel_gate.boxes == [(20, 30, 140, 60)]
    assert engine.jobs[first["key"]].priority < engine.jobs[second["key"]].priority

    frame[35:50, 30:80] = 255
    engine.offer_frame(engine.session, frame, 1.1)
    engine.offer_frame(engine.session, frame, 1.6)
    new_left = engine.frames.get_nowait()
    assert not new_left.right and engine.frames.empty()
    assert not deliver(engine, left, "古い左")
    assert deliver(engine, new_left, "新しい左")
    assert engine.rows[1] is second and second["key"] in engine.jobs

    frame[35:50, 330:390] = 0
    engine.offer_frame(engine.session, frame, 1.7)
    engine.offer_frame(engine.session, frame, 2.2)
    new_right = engine.frames.get_nowait()
    assert new_right.right and engine.frames.empty()
    assert not deliver(engine, right, "古い右")
    assert deliver(engine, new_right, "新しい右")
    assert [r["text"] for r in engine.rows] == ["新しい左", "新しい右"]
    assert len(engine.raw_lines) == 2


def test_right_masks_and_fixed_split_reject_inflight_panel_after_reselection(engine):
    engine.manual_boxes = [(305, 30, 425, 60)]
    frame = scene()
    engine.offer_frame(engine.session, frame, 1)
    left, right = engine.frames.get_nowait(), engine.frames.get_nowait()
    assert np.all(right.pixels[30:60, 20:140] == 127)
    assert deliver(engine, left, "左側の本文")
    assert deliver(engine, right, "除外した文字")
    assert len(engine.rows) == 1
    for t in (1.1, 1.2):
        engine.offer_frame(engine.session, np.zeros_like(frame), t)
        assert engine.divider == 285
    engine.offer_frame(engine.session, np.zeros_like(frame), 1.3)
    assert engine.divider == 285
    engine.config["window_binding"]["screen_divider_ratio"] = None
    engine._rescan_policy()
    engine.force = True
    engine.offer_frame(engine.session, frame, 1.4)
    assert engine.divider is None and engine.panel_gate is None
    assert not deliver(engine, right, "旧メニュー")
    assert engine.frames.get_nowait().divider is None


def test_portrait_and_general_mode_keep_whole_frame(engine):
    for frame in (scene()[:, :350], scene()):
        engine._rescan_policy()
        engine.config["window_binding"]["screen_divider_ratio"] = None
        if frame.shape[1] == 640:
            engine.config["window_binding"]["screen_divider_ratio"] = 285 / 640
            engine.policy = replace(engine.policy, mode="general")
        engine.force = True
        engine.offer_frame(engine.session, frame, 1)
        request = engine.frames.get_nowait()
        assert request.pixels.shape == frame.shape
        assert engine.frames.empty() and engine.divider is None


def test_right_work_reserves_capacity_and_preserves_shared_requests(engine):
    engine.offer_frame(engine.session, scene(), 1)
    left, right = engine.frames.get_nowait(), engine.frames.get_nowait()
    assert deliver(engine, right, "未翻訳の文章")
    assert engine._translation_slot_available(0, 1)
    assert not engine._translation_slot_available(1, 2)
    assert engine._translation_slot_available(1, 3)
    assert deliver(engine, left, "未翻訳の文章")
    assert len(engine.jobs) == 1
    assert engine._translation_slot_available(1, 2)
    assert not engine._translation_slot_available(2, 2)
    assert len(next(iter(engine.jobs.values())).tokens) == 2


def test_badge_motion_does_not_schedule_menu_but_text_changes_do(engine):
    frame = scene()
    engine.offer_frame(engine.session, frame, 1)
    engine.frames.get_nowait()
    panel = engine.frames.get_nowait()
    lines = [
        TextLine("項目", 0.99, (40, y, 170, y + 30), menu_panel=True)
        for y in (60, 150, 240)
    ]
    assert engine.accept_ocr(
        panel.session, lines, 1, 1, request=panel, sequence=panel.sequence
    )
    frame[50:60, 445:455] = 0
    for t in (1.1, 1.5, 3.5):
        engine.offer_frame(engine.session, frame, t)
    assert engine.frames.empty()
    frame[66:84, 350:400] = 250
    for t in (3.6, 4.1):
        engine.offer_frame(engine.session, frame, t)
    assert engine.frames.get_nowait().right


def test_api_batch_keeps_right_job_out_of_left_request(engine):
    from types import SimpleNamespace

    engine.config["translation"]["backend"] = "api"
    engine.config["translation"]["api_advanced"]["batch_enabled"] = True
    engine.offer_frame(engine.session, scene(), 1)
    left, right = engine.frames.get_nowait(), engine.frames.get_nowait()
    assert deliver(engine, right, "右側の説明")
    assert deliver(engine, left, "左側の説明")
    key = min(engine.jobs, key=lambda key: engine.jobs[key].priority)
    pending = engine.jobs.pop(key)
    assert pending.text == "左側の説明"
    adapter = SimpleNamespace(translate_batch=None)
    assert engine._batch_eligible(key, pending)
    assert engine._take_batch(key, pending, adapter) == [(key, pending)]
    assert [job.text for job in engine.jobs.values()] == ["右側の説明"]


def test_existing_single_region_fixtures_are_not_split():
    from pathlib import Path

    from PIL import Image

    paths = list((Path(__file__).parent / "fixtures" / "game_text").glob("*.png"))
    assert paths
    for path in paths:
        with Image.open(path) as image:
            assert locate_divider(np.array(image.convert("RGB"))) is None, path.name
