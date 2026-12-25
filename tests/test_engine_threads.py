import json
import threading
import time

import httpx
import numpy as np

from umaocr.core import ROOT, Region, TextLine, load_settings
from umaocr.engine import Engine


def wait(predicate, timeout=4):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("worker state did not converge")


def test_real_worker_threads_dedup_cancel_and_restart_cache(tmp_path):
    (tmp_path / "config").mkdir()
    (tmp_path / "config/menu_ja_zh.json").write_text(
        '{"entries":{},"version":1}', encoding="utf-8"
    )
    scene = [0]
    started = threading.Event()
    release = threading.Event()
    calls = []

    class Capture:
        def __init__(self, region):
            pass

        def grab(self):
            return np.full((40, 100, 3), scene[0], dtype=np.uint8)

        def close(self):
            pass

    class OCR:
        def __init__(self, config):
            pass

        def recognize(self, frame):
            text = "前の文章" if frame[0, 0, 0] == 0 else "新しい文章"
            return [TextLine(text, 0.99, (0, 0, 100, 40))] * 2

    class Translator:
        def __init__(self, config, timeout):
            pass

        def connect(self):
            return "digest"

        def translate(self, text):
            calls.append(text)
            if text == "前の文章":
                started.set()
                assert release.wait(3)
                return "过期译文"
            return "当前译文"

        def close(self):
            pass

    config = load_settings(ROOT)
    config["translation"]["backend"] = "local"
    config["app"].update(stable_ms=10, max_wait_ms=50, capture_hz=40)
    events = []
    engine = Engine(
        config,
        events.append,
        root=tmp_path,
        ocr_factory=OCR,
        translator_factory=Translator,
        capture_factory=Capture,
    )
    engine.start_workers()
    engine.request_model("load")
    try:
        wait(lambda: engine.online and engine.ocr_ready)
        engine.set_region(Region("fake", (0, 0, 100, 40), (0, 0, 100, 40)))
        engine.set_running(True)
        assert started.wait(2)
        scene[0] = 255
        wait(lambda: engine.rows and engine.rows[0]["text"] == "新しい文章")
        release.set()
        wait(
            lambda: (
                engine.rows
                and all(row["translated"] == "当前译文" for row in engine.rows)
            )
        )
        assert calls == ["前の文章", "新しい文章"]
        assert engine.frames.qsize() <= 1
        engine.set_running(False)
        assert not engine.rows
        engine.set_running(True)
        wait(
            lambda: (
                len(engine.rows) == 2
                and all(row["translated"] == "当前译文" for row in engine.rows)
            )
        )
        assert len(calls) == 2
    finally:
        release.set()
        engine.shutdown()
    assert all(not thread.is_alive() for thread in engine.threads)
    # New process-equivalent cache instance, offline model service.
    restored = Engine(config, lambda event: None, root=tmp_path)
    restored.accept_ocr(
        0, [TextLine("新しい文章", 0.99, (0, 0, 100, 40))], time.monotonic(), 1
    )
    assert restored.rows[0]["translated"] == "当前译文"
    assert restored.rows[0]["source"] == "SQLite 缓存"
    restored.shutdown()


def test_disconnected_worker_stops_pending_network_jobs(tmp_path):
    (tmp_path / "config").mkdir()
    (tmp_path / "config/menu_ja_zh.json").write_text(
        json.dumps({"entries": {}, "version": 1}), encoding="utf-8"
    )
    calls = []

    class OfflineAfterConnect:
        def __init__(self, config, timeout):
            pass

        def connect(self):
            return "digest"

        def translate(self, text):
            calls.append(text)
            raise httpx.ConnectError("connection refused")

        def close(self):
            pass

    engine = Engine(
        load_settings(ROOT),
        lambda event: None,
        root=tmp_path,
        translator_factory=OfflineAfterConnect,
    )
    worker = threading.Thread(target=engine._translation_loop, daemon=True)
    engine.threads.append(worker)
    worker.start()
    engine.request_model("load")
    try:
        wait(lambda: engine.online)
        engine.accept_ocr(
            0,
            [
                TextLine("文章1", 0.99, (0, 0, 100, 30)),
                TextLine("文章2", 0.99, (0, 30, 100, 60)),
            ],
            time.monotonic(),
            1,
        )
        wait(lambda: not engine.online)
        assert len(calls) == 1
        assert not engine.jobs
        assert all(row["source"] == "失败" for row in engine.rows)
    finally:
        engine.shutdown()


def test_new_snapshot_supersedes_inflight_ocr_even_during_grouping(tmp_path, monkeypatch):
    from umaocr import engine as module

    (tmp_path / "config").mkdir()
    (tmp_path / "config/menu_ja_zh.json").write_text('{"entries": {}}', encoding="utf-8")
    engine = Engine(load_settings(), lambda event: None, root=tmp_path)
    frame = np.zeros((100, 200, 3), np.uint8)
    original = module.group_lines

    def replace_frame(*args, **kwargs):
        engine.force = True
        engine.offer_frame(engine.session, 255 - frame, 1)
        return original(*args, **kwargs)

    try:
        engine.force = True
        engine.offer_frame(engine.session, frame, 0)
        old = engine.frames.get_nowait()
        monkeypatch.setattr(module, "group_lines", replace_frame)
        lines = [TextLine("古い文字", .99, (5, 5, 90, 25))]
        assert not engine.accept_ocr(old.session, lines, 0, 1, sequence=old.sequence)
        assert not engine.rows and not engine.jobs
        monkeypatch.setattr(module, "group_lines", original)
        latest = engine.frames.get_nowait()
        current = [TextLine("新しい文字", .99, (5, 5, 90, 25))]
        assert engine.accept_ocr(latest.session, current, 1, 1, sequence=latest.sequence)
        assert [row["text"] for row in engine.rows] == ["新しい文字"]
    finally:
        engine.shutdown()
