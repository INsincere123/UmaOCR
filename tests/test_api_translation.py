import json
import shutil
import threading
import time

import httpx
import pytest

from umaocr import api_translation, translation
from umaocr.api_translation import (
    CREDENTIAL_FILE,
    DEFAULT_API,
    ApiAdapter,
    ApiError,
    read_key,
    validate_api,
    write_key,
)
from umaocr.core import ROOT, TextLine, load_settings, save_settings
from umaocr.engine import Engine
from umaocr.glossary import TranslationPolicy
from umaocr.model_config import DEFAULT_MODEL, effective_settings, profile_for
from umaocr.reset import reset_user_data

KEY = "test-key-not-a-real-credential"


def wait(predicate):
    deadline = time.monotonic() + 4
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("API operation did not finish")


@pytest.fixture
def engine(tmp_path):
    (tmp_path / "config").mkdir()
    for name in ("development.yaml", "menu_ja_zh.json"):
        shutil.copy(ROOT / "config" / name, tmp_path / "config")
    instance = Engine(load_settings(tmp_path), lambda event: None, root=tmp_path)
    yield instance
    instance.shutdown()


def worker(engine):
    thread = threading.Thread(target=engine._translation_loop)
    engine.threads.append(thread)
    thread.start()


def result(content="你好", reason="stop"):
    return {"choices": [{"message": {"content": content}, "finish_reason": reason}]}


def test_api_request_uses_prompt_and_only_common_parameters():
    seen = []

    def handle(request):
        seen.append(request)
        return httpx.Response(200, json=result())

    settings = {**load_settings()["translation"], "backend": "api", "api": DEFAULT_API}
    adapter = ApiAdapter(settings, transport=httpx.MockTransport(handle), key=KEY)
    adapter.connect()
    assert not seen
    effective = effective_settings(settings)
    policy = TranslationPolicy("umamusume", model=effective["model"], profile=profile_for(effective))
    context = policy.prepare("こんにちは")
    assert adapter.translate("こんにちは", context) == "你好"
    request = seen[0]
    assert str(request.url) == DEFAULT_API["base_url"] + "/chat/completions"
    assert request.headers["authorization"] == "Bearer " + KEY
    body = json.loads(request.content)
    assert body == {"model": "hy-mt2-lite", "stream": False,
                    "messages": [{"role": "user", "content": context.prompt}],
                    "max_tokens": 512, "temperature": settings["temperature"]}
    assert context.task == "short" and "仅输出译文" in context.prompt
    adapter.close()


@pytest.mark.parametrize("status,message", [(400, "参数"), (401, "密钥无效"), (403, "拒绝"),
                                           (404, "不存在"), (429, "限流"), (503, "服务错误"), (307, "服务错误")])
def test_http_errors_are_safe_and_never_retried(status, message, caplog):
    calls = []

    def handle(request):
        calls.append(request)
        return httpx.Response(status, text=KEY, headers={"location": "https://other.example"})

    adapter = ApiAdapter({"api": DEFAULT_API}, transport=httpx.MockTransport(handle), key=KEY)
    adapter.connect()
    with pytest.raises(ApiError, match=message) as error:
        adapter.translate("こんにちは")
    assert KEY not in str(error.value) and KEY not in caplog.text
    assert len(calls) == 1
    adapter.close()


@pytest.mark.parametrize("data", [result(""), result(" \n"), result("<think>secret</think>"),
                                  result("截断", "length"), {}, {"choices": None}, {"choices": [None]}])
def test_invalid_results_rejected(data):
    adapter = ApiAdapter({"api": DEFAULT_API}, key=KEY,
                         transport=httpx.MockTransport(lambda request: httpx.Response(200, json=data)))
    adapter.connect()
    with pytest.raises(ApiError):
        adapter.translate("こんにちは")
    adapter.close()


@pytest.mark.parametrize("kind,message", [(httpx.ConnectError, "网络"), (httpx.ReadTimeout, "超时")])
def test_transport_errors_hide_underlying_details(kind, message):
    def handle(request):
        raise kind(KEY, request=request)

    adapter = ApiAdapter({"api": DEFAULT_API}, key=KEY, transport=httpx.MockTransport(handle))
    adapter.connect()
    with pytest.raises(ApiError, match=message) as error:
        adapter.translate("こんにちは")
    assert KEY not in str(error.value)
    adapter.close()


def test_dpapi_roundtrip_corruption_and_encryption_failure(tmp_path, monkeypatch):
    write_key(KEY, tmp_path)
    path = tmp_path / "data" / CREDENTIAL_FILE
    encrypted = path.read_bytes()
    assert KEY.encode() not in encrypted
    assert read_key(tmp_path) == KEY
    original = api_translation.protect
    monkeypatch.setattr(api_translation, "protect", lambda *a, **k: (_ for _ in ()).throw(ValueError("failed")))
    with pytest.raises(ValueError):
        write_key("new-key", tmp_path)
    assert path.read_bytes() == encrypted
    monkeypatch.setattr(api_translation, "protect", original)
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="重新填写"):
        read_key(tmp_path)


def test_atomic_key_save_failure_preserves_previous_key(tmp_path, monkeypatch):
    from pathlib import Path

    write_key(KEY, tmp_path)
    monkeypatch.setattr(Path, "replace", lambda *a: (_ for _ in ()).throw(OSError("denied")))
    with pytest.raises(OSError):
        write_key("new-key", tmp_path)
    assert read_key(tmp_path) == KEY
    assert not (tmp_path / "data/api-credentials.tmp").exists()


@pytest.mark.parametrize("all_data", [False, True])
def test_reset_removes_encrypted_key(tmp_path, all_data):
    write_key(KEY, tmp_path)
    reset_user_data(tmp_path, all_data=all_data)
    assert read_key(tmp_path) == ""


def test_api_works_without_gguf_and_never_constructs_llama(engine, monkeypatch):
    class ForbiddenLocal:
        def __init__(self, *args, **kwargs):
            pytest.fail("local adapter")

    monkeypatch.setattr(translation, "LlamaAdapter", ForbiddenLocal)
    worker(engine)
    engine.request_backend("api", DEFAULT_API, key=KEY, notice_accepted=True)
    wait(lambda: engine.config["translation"].get("backend") == "api")
    engine.request_model("list")
    engine.request_model("load")
    wait(lambda: engine.online and engine.model_state == "loaded")
    assert engine.model_state == "loaded"
    assert engine.config["translation"]["model"] == DEFAULT_MODEL
    saved = (engine.root / "data/user-settings.json").read_text(encoding="utf-8")
    assert KEY not in saved
    restored = load_settings(engine.root)["translation"]
    assert restored["backend"] == "api" and restored["api"] == DEFAULT_API
    assert restored["api_notice_accepted"]
    assert read_key(engine.root) == KEY
    engine.request_model("unload")
    wait(lambda: engine.model_state == "unloaded")
    assert engine.translator.client is None


def test_cache_isolates_backend_url_and_model_but_keeps_manual(engine):
    local_key = engine._translation_key("テスト")
    engine.cache.correct("テスト", "人工译文")
    keys = {local_key}
    for api in (DEFAULT_API, {**DEFAULT_API, "model": "another"},
                {**DEFAULT_API, "base_url": "https://other.example/v1"}):
        engine._commit_backend(("api", api, KEY, True, False))
        keys.add(engine._translation_key("テスト"))
        assert engine.cache.lookup("テスト", engine._translation_key("テスト"))[0] == "人工译文"
    assert len(keys) == 4
    engine._commit_backend(("local", DEFAULT_API, None, False, False))
    assert engine._translation_key("テスト") == local_key
    assert engine.policy.model == DEFAULT_MODEL


def test_save_failure_rolls_back_key_and_config(engine, monkeypatch):
    from umaocr import engine as module

    write_key(KEY, engine.root)
    previous = dict(engine.config["translation"])
    monkeypatch.setattr(module, "save_settings", lambda *a: (_ for _ in ()).throw(OSError("denied")))
    with pytest.raises(OSError):
        engine._commit_backend(("api", DEFAULT_API, "replacement", True, False))
    assert engine.config["translation"] == previous
    assert read_key(engine.root) == KEY


def test_release_failure_keeps_original_backend(engine):
    class Resident:
        def connect(self):
            return "digest"

        def unload(self):
            raise RuntimeError("release failed")

        def close(self):
            pass

    # Install through the existing injection point so the worker owns it.
    engine.translator_factory = lambda *a, **k: Resident()
    worker(engine)
    engine.request_model("load")
    wait(lambda: engine.model_state == "loaded")
    engine.request_backend("api", DEFAULT_API, key=KEY)
    wait(lambda: engine.model_state == "unload_failed")
    assert engine.config["translation"].get("backend", "local") == "local"
    assert read_key(engine.root) == ""


def test_switch_discards_inflight_result_and_resumes_current_mode(engine):
    started, release = threading.Event(), threading.Event()
    calls = []

    class Translator:
        def __init__(self, settings, timeout):
            self.backend = settings.get("backend", "local")

        def connect(self):
            calls.append(self.backend)
            return self.backend

        def translate(self, text):
            started.set()
            assert release.wait(3)
            return "旧结果"

        def unload(self):
            pass

        def close(self):
            pass

    engine.translator_factory = Translator
    worker(engine)
    engine.request_model("load")
    wait(lambda: engine.online)
    engine.accept_ocr(0, [TextLine("新しい文章", .99, (0, 0, 100, 30))], time.monotonic(), 1)
    assert started.wait(2)
    old_key = engine.rows[0]["key"]
    engine.running = True
    engine.request_backend("api", DEFAULT_API, key=KEY)
    release.set()
    wait(lambda: calls == ["local", "api"] and engine.online)
    assert engine.cache.lookup("新しい文章", old_key) is None
    assert engine.rows[0]["key"] != old_key
    engine.request_backend("local")
    wait(lambda: calls == ["local", "api", "local"] and engine.online)
    assert engine.config["translation"]["model"] == DEFAULT_MODEL


def test_url_normalization_and_legacy_default(engine):
    assert validate_api({"base_url": "HTTPS://EXAMPLE.COM:443/v1/", "model": " model "}) == {
        "base_url": "https://example.com/v1", "model": "model"}
    for url in ("file:///x", "https://user:pass@example.com/v1", "https://example.com/v1?secret=x"):
        with pytest.raises(ValueError):
            validate_api({"base_url": url, "model": "model"})
    save_settings(engine.config, engine.root)
    assert load_settings(engine.root)["translation"]["backend"] == "local"


def api_worker(engine, handle, now, *, advanced=None, texts=None):
    from umaocr.api_limits import ApiLimiter

    engine.api_limiter = ApiLimiter(clock=lambda: now[0])
    engine._commit_backend(("api", DEFAULT_API, KEY, True, False,
                            {"concurrency": 1, "request_interval_seconds": 2.0,
                             **(advanced or {}), "batch_enabled": False}))
    engine.translator_factory = lambda settings, timeout: ApiAdapter(
        settings, timeout, transport=httpx.MockTransport(handle), key=KEY)
    worker(engine)
    engine.request_model("load")
    wait(lambda: engine.model_state == "loaded")
    engine.accept_ocr(engine.session, [TextLine(text, .99, (0, i * 90, 150, i * 90 + 30))
                                      for i, text in enumerate(texts or ["新しい文章", "次の文章"])], time.monotonic(), 1)


def test_queue_waits_for_cooldown_then_resumes_without_losing_other_rows(engine):
    now, calls = [0.0], []
    events = []
    engine.emit = events.append

    def handle(request):
        calls.append(now[0])
        if len(calls) == 1:
            return httpx.Response(429, headers={"Retry-After": "45"},
                                  json={"error": {"message": "requests per minute exceeded"}})
        return httpx.Response(200, json=result("这是译文"))

    api_worker(engine, handle, now)
    wait(lambda: any(e["type"] == "api_wait" and e["seconds"] == 45 for e in events))
    assert calls == [0]
    assert engine.metrics["model_requests"] == 1
    assert not any(row.get("final_failed") for row in engine.rows)
    assert len(engine.jobs) == 2
    now[0] = 44
    wait(lambda: any(e["type"] == "api_wait" and e["seconds"] == 1 for e in events))
    assert calls == [0]
    now[0] = 45
    wait(lambda: len(calls) == 2)
    assert calls == [0, 45]
    now[0] = 47
    wait(lambda: all(row["translated"] for row in engine.rows))
    assert calls == [0, 45, 47]
    assert engine.metrics["model_requests"] == 3
    assert any(e["type"] == "api_wait" and e["seconds"] == 0 for e in events)


def test_queue_429_retries_are_bounded_and_backoff_applies_to_next_row(engine):
    now, calls = [0.0], []

    def handle(request):
        calls.append(now[0])
        return httpx.Response(429, json={"error": {"code": "limit_exceeded"}})

    api_worker(engine, handle, now)
    wait(lambda: len(calls) == 1 and len(engine.jobs) == 2)
    now[0] = 30
    wait(lambda: len(calls) == 2 and len(engine.jobs) == 2)
    now[0] = 90
    wait(lambda: len(calls) == 3 and any(row.get("final_failed") for row in engine.rows))
    assert sum(bool(row.get("final_failed")) for row in engine.rows) == 1
    assert len(engine.jobs) == 1
    # The third rejection still cools the entire queue before another sentence.
    assert engine.api_limiter.remaining(engine.translator.scope) == 120
    assert calls == [0, 30, 90]


def test_page_change_and_disconnect_during_cooldown_never_send_old_text(engine):
    now, bodies = [0.0], []

    def handle(request):
        bodies.append(json.loads(request.content))
        if len(bodies) == 1:
            return httpx.Response(429)
        return httpx.Response(200, json=result())

    api_worker(engine, handle, now)
    wait(lambda: len(bodies) == 1 and len(engine.jobs) == 2)
    engine.accept_ocr(engine.session, [TextLine("別のページ", .99, (0, 0, 150, 30))], time.monotonic(), 2)
    engine.request_model("unload")
    wait(lambda: engine.model_state == "unloaded")
    engine.request_model("load")
    wait(lambda: engine.model_state == "loaded")
    assert engine.api_limiter.remaining(engine.translator.scope) == 30
    now[0] = 30
    wait(lambda: len(bodies) == 2 and engine.rows[0]["translated"])
    assert "別のページ" in bodies[1]["messages"][0]["content"]
    assert "新しい文章" not in bodies[1]["messages"][0]["content"]


def test_known_exhausted_quota_stops_queue_until_user_reconnects(engine):
    now, calls = [0.0], []

    def handle(request):
        calls.append(now[0])
        return httpx.Response(429, json={"error": {"code": "insufficient_quota", "message": KEY}})

    api_worker(engine, handle, now)
    wait(lambda: engine.model_state == "failed")
    assert not engine.online and not engine.jobs
    assert calls == [0]
    assert "余额或可用额度不足" in next(row["error"] for row in engine.rows if row["error"])
    assert all(KEY not in row["error"] for row in engine.rows)


def test_shutdown_during_cooldown_is_immediate(engine):
    now = [0.0]
    api_worker(engine, lambda request: httpx.Response(429, headers={"Retry-After": "3600"}), now)
    wait(lambda: engine.api_limiter.remaining(engine.translator.scope) == 3600)
    started = time.monotonic()
    report = engine.shutdown()
    assert report["worker_threads_stopped"]
    assert time.monotonic() - started < 1


def test_connection_test_and_translation_share_limits_without_extra_http():
    from umaocr.api_limits import ApiDeferred, ApiLimiter

    gate = ApiLimiter(clock=lambda: 0)
    calls = []

    def handle(request):
        calls.append(request)
        return httpx.Response(429, headers={"Retry-After": "60"})

    translation = ApiAdapter({"api": DEFAULT_API}, key=KEY, limiter=gate, transport=httpx.MockTransport(handle))
    connection_test = ApiAdapter({"api": DEFAULT_API}, key=KEY, limiter=gate, transport=httpx.MockTransport(handle))
    try:
        translation.connect()
        connection_test.connect()
        with pytest.raises(ApiDeferred, match="60 秒"):
            translation.translate("こんにちは")
        with pytest.raises(ApiDeferred, match="60 秒") as error:
            connection_test.translate("こんにちは")
        assert not error.value.rate_limited  # Rejected locally, no second HTTP call.
        assert len(calls) == 1
    finally:
        translation.close()
        connection_test.close()


def test_advanced_options_roundtrip_without_changing_translation_cache(engine):
    settings = engine.config["translation"]
    assert settings["api_advanced"] == {"concurrency": 4, "request_interval_seconds": 0, "batch_enabled": True}
    engine._commit_backend(("api", DEFAULT_API, KEY, True, False))
    old_key = engine._translation_key("テスト")
    advanced = {"concurrency": 2, "request_interval_seconds": .75, "batch_enabled": True}
    engine._commit_backend(("api", DEFAULT_API, None, True, False, advanced))
    assert load_settings(engine.root)["translation"]["api_advanced"] == advanced
    assert engine._translation_key("テスト") == old_key


def test_two_slow_requests_really_overlap_and_share_start_interval(engine):
    now, starts = [0.0], []
    release = threading.Event()
    lock = threading.Lock()
    counts = {"active": 0, "peak": 0}

    def handle(request):
        with lock:
            counts["active"] += 1
            counts["peak"] = max(counts["active"], counts["peak"])
            starts.append(now[0])
        assert release.wait(4)
        with lock:
            counts["active"] -= 1
        return httpx.Response(200, json=result())

    try:
        api_worker(engine, handle, now, advanced={"concurrency": 2, "request_interval_seconds": 1.5})
        wait(lambda: len(starts) == 1)
        now[0] = 1.4
        time.sleep(.1)
        assert len(starts) == 1
        now[0] = 1.5
        wait(lambda: len(starts) == 2)
        assert counts["peak"] == 2 and starts == [0, 1.5]
        release.set()
        wait(lambda: all(row["translated"] for row in engine.rows))
        assert engine.metrics["model_requests"] == 2
    finally:
        release.set()


def test_parallel_requests_finish_out_of_order_and_old_results_die_on_config_switch(engine):
    now = [0.0]
    release = [threading.Event(), threading.Event()]
    started = []

    def handle(request):
        index = len(started)
        started.append(index)
        assert release[index].wait(4)
        return httpx.Response(200, json=result(f"译文{index}"))

    try:
        api_worker(engine, handle, now, advanced={"concurrency": 2, "request_interval_seconds": 0})
        wait(lambda: len(started) == 2)
        old_keys = [row["key"] for row in engine.rows]
        # A change while both requests are active invalidates both before draining them.
        engine.request_backend("api", {**DEFAULT_API, "model": "other"},
                               advanced={"concurrency": 1, "request_interval_seconds": 3})
        release[1].set()
        wait(lambda: len(engine.active_requests) == 1)
        assert engine.model_state == "switching"
        release[0].set()
        wait(lambda: engine.config["translation"]["api"]["model"] == "other")
        assert all(not row["translated"] for row in engine.rows)
        assert all(engine.cache.lookup(row["text"], key) is None for row, key in zip(engine.rows, old_keys))
        assert engine.config["translation"]["api_advanced"]["concurrency"] == 1
    finally:
        for event in release:
            event.set()


def test_parallel_429_stops_new_dispatch_while_other_request_can_finish(engine):
    now, calls = [0.0], []
    first, second = threading.Event(), threading.Event()
    lock = threading.Lock()

    def handle(request):
        with lock:
            index = len(calls)
            calls.append(now[0])
        if index == 0:
            assert first.wait(4)
            return httpx.Response(429)
        if index == 1:
            assert second.wait(4)
        return httpx.Response(200, json=result())

    try:
        api_worker(engine, handle, now, advanced={"concurrency": 2, "request_interval_seconds": 0},
                   texts=["新しい文章", "次の文章", "第三の文章"])
        wait(lambda: len(calls) == 2)
        first.set()
        wait(lambda: engine.api_limiter.cooldown(engine.translator.scope)[0] == 30)
        second.set()
        wait(lambda: not engine.active_requests)
        assert len(calls) == 2
        assert engine.api_limiter.cooldown(engine.translator.scope)[0] == 30
        now[0] = 30
        wait(lambda: all(row["translated"] for row in engine.rows))
        assert len(calls) == 4
    finally:
        first.set()
        second.set()


def test_parallel_results_remain_attached_to_their_text_when_finishing_out_of_order(engine):
    now, started = [0.0], []
    first, second = threading.Event(), threading.Event()

    def handle(request):
        prompt = json.loads(request.content)["messages"][0]["content"]
        is_first = "新しい文章" in prompt
        started.append(is_first)
        assert (first if is_first else second).wait(4)
        return httpx.Response(200, json=result("第一句" if is_first else "第二句"))

    try:
        api_worker(engine, handle, now, advanced={"concurrency": 2, "request_interval_seconds": 0})
        wait(lambda: len(started) == 2)
        second.set()
        wait(lambda: next(row for row in engine.rows if row["text"] == "次の文章")["translated"] == "第二句")
        assert not next(row for row in engine.rows if row["text"] == "新しい文章")["translated"]
        first.set()
        wait(lambda: all(row["translated"] for row in engine.rows))
        assert {row["text"]: row["translated"] for row in engine.rows} == {"新しい文章": "第一句", "次の文章": "第二句"}
    finally:
        first.set()
        second.set()


def test_shutdown_joins_parallel_api_requests_and_releases_slots(engine):
    now, calls = [0.0], []

    def handle(request):
        calls.append(request)
        assert engine.stop.wait(3)
        return httpx.Response(200, json=result())

    api_worker(engine, handle, now, advanced={"concurrency": 2, "request_interval_seconds": 0})
    wait(lambda: len(calls) == 2)
    report = engine.shutdown()
    assert report["worker_threads_stopped"]
    assert not engine.active_requests
    assert engine.api_limiter._state(engine.translator.scope)["active"] == 0
