import json
import queue
import time

import httpx
import numpy as np
import pytest

from umaocr.cache import TranslationCache
from umaocr.core import (
    ROOT,
    ChangeGate,
    Region,
    TextLine,
    latest_put,
    load_settings,
    normalize,
)
from umaocr.engine import Engine
from umaocr.translation import LlamaAdapter


@pytest.fixture
def project(tmp_path):
    (tmp_path / "config").mkdir()
    (tmp_path / "config/menu_ja_zh.json").write_text(
        json.dumps({"version": 1, "entries": {"戻る": "返回"}}), encoding="utf-8"
    )
    return tmp_path


def test_persistent_cache_and_manual_precedence(project):
    path = project / "data/cache.db"
    glossary = project / "config/menu_ja_zh.json"
    cache = TranslationCache(path, glossary)
    key = cache.key("戻る", "model1")
    cache.store(key, "戻る", "错误自动译文")
    assert cache.lookup("戻る", key) == ("返回", "菜单词典")
    cache.correct("戻る", "人工返回")
    assert cache.lookup("戻る", key) == ("人工返回", "人工修正")
    auto_key = cache.key("新しい文章", "model1")
    cache.store(auto_key, "新しい文章", "新句子")
    cache.close()
    restored = TranslationCache(path, glossary)
    assert restored.lookup("新しい文章", auto_key) == ("新句子", "SQLite 缓存")
    assert restored.lookup("戻る", restored.key("戻る", "model2")) == (
        "人工返回",
        "人工修正",
    )
    assert restored.lookup("新しい文章", restored.key("新しい文章", "model2")) is None
    restored.close()


def test_glossary_revision_changes_automatic_key(project):
    glossary = project / "config/menu_ja_zh.json"
    cache = TranslationCache(project / "cache.db", glossary)
    old = cache.key("文章", "digest")
    cache.close()
    glossary.write_text(
        json.dumps({"version": 2, "entries": {"戻る": "返回菜单"}}), encoding="utf-8"
    )
    updated = TranslationCache(project / "cache.db", glossary)
    assert updated.key("文章", "digest") != old
    updated.close()


def test_normalization_preserves_semantics():
    assert normalize("  スピードが10\n上がらない。 ") == "スピードが10 上がらない。"
    assert normalize("10%") != normalize("１０％")


def test_latest_frame_queue_never_grows():
    frames = queue.Queue(maxsize=1)
    for index in range(1000):
        latest_put(frames, index)
    assert frames.qsize() == 1
    assert frames.get_nowait() == 999


def test_small_new_text_and_digit_change_are_not_lost():
    image = np.zeros((300, 1000, 3), dtype=np.uint8)
    gate = ChangeGate()
    gate.observe(image, 0, force=True)
    small = image.copy()
    small[10:18, 10:18] = 255
    assert gate.observe(small, 1) is None
    assert gate.observe(small, 1.3) is not None
    gate.boxes = [(0, 0, 1000, 30)]
    digit = small.copy()
    digit[10:14, 500:506] = 255
    assert gate.observe(digit, 1.4) is None
    assert gate.observe(digit, 1.7) is not None


def test_gate_static_animation_and_max_wait():
    gate = ChangeGate()
    image = np.zeros((100, 200, 3), dtype=np.uint8)
    assert gate.observe(image, 0) is None
    assert gate.observe(image, 0.25) == 0
    gate.boxes = [(10, 10, 90, 30)]
    animation = image.copy()
    animation[70:90, 10:80] = 255
    assert gate.observe(animation, 0.5) is None
    assert gate.observe(animation, 0.8) is None
    assert gate.observe(image, 1) is None
    for index in range(1, 11):
        changing = image.copy()
        changing[10:30, 10:90] = 255 if index % 2 else 100
        result = gate.observe(changing, 1 + index / 10)
        if result is not None:
            break
    assert result is not None


def make_engine(project):
    engine = Engine(load_settings(ROOT), lambda event: None, root=project)
    engine.online = True
    engine.digest = "model"
    return engine


def line(text, confidence=0.99):
    return TextLine(text, confidence, (0, 0, 100, 30))


def test_dedup_stale_result_and_corrections(project):
    engine = make_engine(project)
    engine.accept_ocr(0, [line("文章A"), line("文章A")], time.monotonic(), 20)
    assert len(engine.jobs) == 1
    key = engine.rows[0]["key"]
    engine.inflight.add(key)
    engine.accept_ocr(0, [line("文章B")], time.monotonic(), 20)
    engine.complete_translation(key, "文章A", result="译文A")
    assert engine.rows[0]["text"] == "文章B"
    assert not engine.rows[0]["translated"]
    old_session = engine.session
    engine.set_running(False)
    engine.accept_ocr(old_session, [line("旧页面")], time.monotonic(), 20)
    assert engine.rows == []
    engine.accept_ocr(engine.session, [line("文章A")], time.monotonic(), 20)
    assert engine.rows[0]["translated"] == "译文A"
    engine.correct("文章A", "人工修正A")
    engine.complete_translation(key, "文章A", result="迟到译文")
    assert engine.rows[0]["translated"] == "人工修正A"
    engine.shutdown()


def test_failed_low_confidence_empty_and_no_retry_storm(project):
    engine = make_engine(project)
    lines = [line("信頼できる文章"), line("誤字", confidence=0.2)]
    engine.accept_ocr(0, lines, time.monotonic(), 20)
    assert len(engine.jobs) == 1
    key = engine.rows[0]["key"]
    engine.jobs.clear()
    engine.complete_translation(key, "信頼できる文章", error="timeout")
    assert engine.cache.lookup("信頼できる文章", key) is None
    engine.accept_ocr(0, lines, time.monotonic(), 20)
    assert not engine.jobs
    assert engine.rows[1]["source"] == "待确认"
    engine.accept_ocr(0, [], time.monotonic(), 20)
    assert engine.rows == []
    engine.shutdown()


def test_inflight_request_is_shared_across_current_duplicates(project):
    engine = make_engine(project)
    engine.accept_ocr(0, [line("文章")], time.monotonic(), 20)
    key = engine.rows[0]["key"]
    engine.inflight.add(key)
    engine.accept_ocr(0, [line("文章"), line("文章")], time.monotonic(), 20)
    assert key not in engine.jobs
    engine.complete_translation(key, "文章", result="译文")
    assert [row["translated"] for row in engine.rows] == ["译文", "译文"]
    engine.shutdown()


def test_database_unavailable_keeps_dictionary(project):
    (project / "data").write_text("not a directory", encoding="utf-8")
    engine = make_engine(project)
    assert engine.cache is None
    engine.accept_ocr(0, [line("戻る")], time.monotonic(), 20)
    assert engine.rows[0]["translated"] == "返回"
    with pytest.raises(RuntimeError):
        engine.correct("戻る", "返回")
    engine.shutdown()


def test_runtime_database_write_failure_keeps_translation_and_warning(project):
    events = []
    engine = make_engine(project)
    engine.emit = events.append
    engine.cache.connection.execute("PRAGMA query_only=ON")
    engine.accept_ocr(0, [line("文章")], time.monotonic(), 1)
    key = engine.rows[0]["key"]
    engine.complete_translation(key, "文章", result="译文")
    assert engine.rows[0]["translated"] == "译文"
    assert engine.cache.lookup("文章", key)[0] == "译文"
    assert any(event["type"] == "warning" for event in events)
    engine.shutdown()


@pytest.mark.parametrize(
    "payload",
    [
        {"choices": [{"message": {"content": ""}, "finish_reason": "stop"}]},
        {"choices": [{"message": {"content": "译文"}, "finish_reason": "length"}]},
        {"choices": []},
    ],
)
def test_translation_rejects_failed_output(payload):
    adapter = LlamaAdapter(
        load_settings()["translation"],
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json=payload)
        ),
    )
    with pytest.raises(RuntimeError):
        adapter.translate("テスト")
    adapter.close()


def test_translation_timeout_is_bounded_and_reaches_caller():
    def timeout(request):
        assert request.extensions["timeout"]["read"] == 15
        raise httpx.ReadTimeout("timeout", request=request)

    adapter = LlamaAdapter(
        load_settings()["translation"], transport=httpx.MockTransport(timeout)
    )
    with pytest.raises(httpx.ReadTimeout):
        adapter.translate("テスト")
    adapter.close()


def test_region_validation():
    with pytest.raises(ValueError):
        Region("display", (0, 0, 1920, 1080), (-1, 0, 200, 200)).validate()
