import json
import shutil
import threading
import time
from dataclasses import replace

import httpx
import pytest

from umaocr.api_batch import batch_prompt, parse_batch
from umaocr.api_limits import ApiDeferred, ApiLimiter, validate_advanced
from umaocr.api_translation import DEFAULT_API, ApiAdapter, api_identity
from umaocr.core import ROOT, TextLine, load_settings
from umaocr.engine import Engine
from umaocr.glossary import TranslationPolicy


def response(content, reason="stop"):
    return httpx.Response(200, json={"choices": [{"message": {"content": content}, "finish_reason": reason}]})


def test_batch_uses_compact_per_item_prompts_without_cross_item_terms():
    from umaocr.glossary import Term
    from umaocr.model_config import HY_PREFIX

    policy = TranslationPolicy("umamusume", (Term("スキル", "技能", "基础"),))
    short, game = policy.prepare("ありがとう！"), policy.prepare("スキルを獲得した")
    calls = []

    def handle(request):
        body = json.loads(request.content)
        calls.append(body)
        prompt = body["messages"][0]["content"]
        items = json.loads(prompt.split("\n", 1)[1])
        assert items[0] == {"id": "a", "instructions": HY_PREFIX + short.text}
        assert "スキル" not in items[0]["instructions"]
        assert items[1]["instructions"] == game.prompt and "技能" in game.prompt
        assert "Never merge items" in prompt
        return response('[{"id":"b","translation":"获得技能"},{"id":"a","translation":"谢谢！"}]')

    adapter = ApiAdapter({"api": DEFAULT_API}, key="mock", transport=httpx.MockTransport(handle))
    try:
        adapter.connect()
        assert adapter.translate_batch([("a", short), ("b", game)]) == {"a": "谢谢！", "b": "获得技能"}
        assert len(calls) == 1
    finally:
        adapter.close()


def wait(predicate):
    deadline = time.monotonic() + 4
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(.01)
    raise AssertionError("batch worker did not finish")


@pytest.fixture
def engine(tmp_path):
    (tmp_path / "config").mkdir()
    for name in ("development.yaml", "menu_ja_zh.json"):
        shutil.copy(ROOT / "config" / name, tmp_path / "config")
    config = load_settings(tmp_path)
    config["translation"]["mode"] = "general"
    instance = Engine(config, lambda event: None, root=tmp_path)
    instance._commit_backend(("api", DEFAULT_API, None, False, False))
    instance.online = True
    instance.model_state = "loaded"
    instance.digest = api_identity(instance.config["translation"])
    yield instance
    instance.shutdown()


def populate(engine, texts=None):
    texts = texts or ["新しい文章", "次の文章", "第三の文章"]
    engine.accept_ocr(engine.session, [TextLine(text, .99, (0, i * 90, 180, i * 90 + 30))
                                      for i, text in enumerate(texts)], time.monotonic(), 1)


def take(engine, adapter):
    with engine.lock:
        key = min(engine.jobs, key=lambda key: engine.jobs[key].priority)
        job = engine.jobs.pop(key)
        engine.inflight.add(key)
        engine.inflight_requests[key] = job.request_id
        engine.active_requests[job.request_id] = job
        return engine._take_batch(key, job, adapter)


def adapter_for(engine, handler):
    adapter = ApiAdapter(engine.config["translation"], key="mock-only",
                         transport=httpx.MockTransport(handler), limiter=engine.api_limiter)
    adapter.on_request = engine._api_request_started
    adapter.connect()
    return adapter


def valid_batch(request):
    prompt = json.loads(request.content)["messages"][0]["content"]
    items = json.loads(prompt.split("\n", 1)[1])
    return response(json.dumps([{"id": item["id"], "translation": f"译文{item['id']}"}
                                for item in reversed(items)]))


@pytest.mark.parametrize("content,expected", [
    ('[{"id":"b","translation":"乙"},{"id":"a","translation":"甲"}]', {"a": "甲", "b": "乙"}),
    ('```json\n[{"id":"a","translation":"甲"}]\n```', {"a": "甲"}),
    ('[{"id":"a","translation":"甲"},{"id":"a","translation":"重复"},'
     '{"id":"b","translation":"乙"},{"id":"unknown","translation":"忽略"}]', {"b": "乙"}),
    ('[{"id":"a","translation":" "},{"id":[],"translation":"错"}]', {}),
    ('说明：[{"id":"a","translation":"甲"}]', {}),
    ('{"a":"甲"}', {}), ('[', {}),
])
def test_parser_never_guesses_identity(content, expected):
    assert parse_batch(content, {"a", "b"}) == expected


@pytest.mark.parametrize("reason,content", [("length", "[]"), ("stop", "<think>secret</think>"),
                                           ("stop", " "), ("stop", "invalid json")])
def test_invalid_batch_output_returns_no_candidates(reason, content):
    policy = TranslationPolicy("general")
    adapter = ApiAdapter({"api": DEFAULT_API}, key="mock", transport=httpx.MockTransport(
        lambda request: response(content, reason)))
    try:
        adapter.connect()
        assert adapter.translate_batch([("a", policy.prepare("文章")), ("b", policy.prepare("次"))]) == {}
    finally:
        adapter.close()


def test_batch_echo_rejects_only_affected_item_without_storing_or_retrying(engine):
    def handler(request):
        prompt = json.loads(request.content)["messages"][0]["content"]
        items = json.loads(prompt.split("\n", 1)[1])
        return response(json.dumps([
            {"id": item["id"], "translation": item["instructions"] if i == 0 else "正常译文"}
            for i, item in enumerate(items)
        ]))

    populate(engine, ["第一の文章", "第二の文章"])
    adapter = adapter_for(engine, handler)
    try:
        selected = take(engine, adapter)
        engine._perform_batch(adapter, selected)
        bad, good = engine.rows
        assert not bad["translated"] and "复述了提示指令" in bad["error"]
        assert engine.cache.lookup(bad["text"], bad["key"]) is None
        assert good["translated"] == "正常译文"
        assert not engine.jobs and not engine.inflight and not engine.active_requests
        assert engine.metrics["api_http_requests"] == 1
    finally:
        adapter.close()


def test_batch_parameters_and_independent_prompts(engine):
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return valid_batch(request)

    populate(engine)
    adapter = adapter_for(engine, handler)
    try:
        selected = take(engine, adapter)
        assert len(selected) == 3
        engine._perform_batch(adapter, selected)
        assert all(row["translated"] for row in engine.rows)
        assert len(bodies) == 1
        assert bodies[0]["max_tokens"] == engine.config["translation"]["num_predict"] * 3
        assert bodies[0]["temperature"] == engine.config["translation"]["temperature"]
        assert "response_format" not in bodies[0]
        assert engine.metrics["api_http_requests"] == engine.metrics["api_batches"] == 1
        assert not engine.active_requests and not engine.inflight
        for row in engine.rows:
            assert engine.cache.lookup(row["text"], row["key"])[0] == row["translated"]
    finally:
        adapter.close()


@pytest.mark.parametrize("texts,expected", [(["文" * 400] * 4, 1),
    (["一" * 400, "二" * 400, "三" * 400, "四" * 400], 3),
    (["長" * 401, "短い文章"], 1),
    ([f"文章{i}" for i in range(6)], 4), (["一文だけ"], 1)])
def test_group_size_source_limits_and_duplicate_keys(engine, texts, expected):
    populate(engine, texts)
    selected = take(engine, ApiAdapter({"api": DEFAULT_API}))
    assert len(selected) == expected


@pytest.mark.parametrize("exclude", ["manual", "fallback", "prompt", "disabled"])
def test_ineligible_first_job_uses_single_request(engine, exclude):
    populate(engine)
    key = next(iter(engine.jobs))
    job = engine.jobs[key]
    if exclude == "prompt":
        engine.jobs[key] = replace(job, context=replace(job.context, prompt="x" * 12001))
    elif exclude == "disabled":
        engine.config["translation"]["api_advanced"]["batch_enabled"] = False
    else:
        engine.jobs[key] = replace(job, **(
            {"purpose": "manual"} if exclude == "manual" else {"batch_attempted": True}))
    assert len(take(engine, ApiAdapter({"api": DEFAULT_API}))) == 1


def test_cache_recheck_leaves_one_single_request(engine):
    calls = []
    populate(engine, ["新しい文章", "次の文章"])
    adapter = adapter_for(engine, lambda request: (calls.append(request), response("单句"))[1])
    try:
        selected = take(engine, adapter)
        key, job = selected[0]
        engine._store_translation_result(key, job.text, "已缓存", job.context)
        engine._perform_batch(adapter, selected)
        assert [row["translated"] for row in engine.rows] == ["已缓存", "单句"]
        assert len(calls) == 1 and not engine.metrics["api_batches"]
    finally:
        adapter.close()


def test_partial_batch_only_requeues_bad_item_once(engine):
    populate(engine)
    adapter = adapter_for(engine, lambda request: response(json.dumps([
        {"id": str(job.request_id), "translation": "成功"} for _, job in selected[:2]])))
    try:
        selected = take(engine, adapter)
        engine._perform_batch(adapter, selected)
        assert sum(bool(row["translated"]) for row in engine.rows) == 2
        assert len(engine.jobs) == engine.metrics["batch_fallbacks"] == 1
        fallback = take(engine, adapter)
        assert len(fallback) == 1 and fallback[0][1].batch_attempted
        engine._perform_translation(adapter, *fallback[0])
        assert engine.metrics["api_http_requests"] == 2
        assert not engine.jobs
    finally:
        adapter.close()


@pytest.mark.parametrize("invalidate", ["page", "pause", "text", "correction", "manual", "dictionary", "unload", "exit"])
def test_late_results_do_not_store_invalid_item_but_keep_other_items(engine, invalidate):
    populate(engine)
    selected = None

    def handler(request):
        key, job = selected[0]
        with engine.lock:
            if invalidate == "page":
                engine.page_generation += 1
            elif invalidate == "pause":
                engine.session += 1
            elif invalidate == "exit":
                engine.stop.set()
            elif invalidate == "unload":
                engine.online = False
            elif invalidate == "correction":
                engine.correct(job.text, "人工优先")
            elif invalidate == "manual":
                engine.cache_write_generations[key] = job.write_generation + 1
            elif invalidate == "dictionary":
                engine.text_revisions[job.text] = job.context.request_revision + 1
            else:
                engine.rows[0]["text_version"] += 1
        return valid_batch(request)

    adapter = adapter_for(engine, handler)
    try:
        selected = take(engine, adapter)
        engine._perform_batch(adapter, selected)
        key, job = selected[0]
        if invalidate == "correction":
            assert engine.rows[0]["translated"] == "人工优先"
        else:
            assert not engine.rows[0]["translated"]
        assert engine.cache.lookup(job.text, key) is None or invalidate == "correction"
        if invalidate in ("text", "correction", "manual", "dictionary"):
            assert all(row["translated"] for row in engine.rows[1:])
        else:
            assert all(not row["translated"] for row in engine.rows[1:])
        assert not engine.active_requests
    finally:
        adapter.close()


def test_batch_429_keeps_shared_cooldown_retry_count_and_fallback_identity(engine):
    now = [0.0]
    engine.api_limiter = ApiLimiter(clock=lambda: now[0])
    populate(engine)
    adapter = adapter_for(engine, lambda request: httpx.Response(429))
    try:
        selected = take(engine, adapter)
        engine._perform_batch(adapter, selected)
        assert len(engine.jobs) == 3
        assert all(job.rate_limit_retries == 1 for job in engine.jobs.values())
        assert engine.api_limiter.remaining(adapter.scope) == 30
        assert engine.metrics["api_http_requests"] == 1
        with pytest.raises(ApiDeferred):
            adapter.translate("不会联网")
        now[0] = 30
        adapter.transport = None
        adapter.client.close()
        adapter.client = httpx.Client(transport=httpx.MockTransport(lambda request: response("bad")),
                                    base_url=DEFAULT_API["base_url"] + "/")
        selected = take(engine, adapter)
        engine._perform_batch(adapter, selected)
        assert all(job.batch_attempted and job.rate_limit_retries == 1 for job in engine.jobs.values())
        assert len({job.request_id for job in engine.jobs.values()} & {job.request_id for _, job in selected}) == 0
    finally:
        adapter.close()


def test_defaults_persist_and_batch_toggle_preserves_display(engine):
    assert validate_advanced({})["batch_enabled"] is True
    populate(engine)
    engine.rows[0]["translated"] = "保留显示"
    old = engine._translation_key("新しい文章")
    engine._set_api_advanced(validate_advanced({"batch_enabled": False}))
    assert engine.rows[0]["translated"] == "保留显示"
    assert old != engine._translation_key("新しい文章")
    assert not load_settings(engine.root)["translation"]["api_advanced"]["batch_enabled"]
    assert engine.model_state == "loaded" and engine.online
    assert engine.metrics["api_http_requests"] == 0


def test_worker_batches_without_adding_wait_or_changing_request_count(engine):
    calls = []

    def handler(request):
        calls.append(request)
        return valid_batch(request)

    adapter = adapter_for(engine, handler)
    engine.translator_factory = lambda settings, timeout: adapter
    populate(engine, [f"文章{i}" for i in range(8)])
    thread = threading.Thread(target=engine._translation_loop)
    engine.threads.append(thread)
    # Worker constructs its adapter only through an explicit load command.
    engine.model_state = "unloaded"
    engine.request_model("load")
    thread.start()
    wait(lambda: len(engine.rows) == 8 and all(row["translated"] for row in engine.rows))
    assert len(calls) == engine.metrics["api_batches"] == 2
    assert engine.metrics["api_http_requests"] == 2


def test_prompt_preserves_each_context():
    contexts = [(str(i), TranslationPolicy("general").prepare(text))
                for i, text in enumerate(["こんにちは", "また明日"])]
    payload = json.loads(batch_prompt(contexts).split("\n", 1)[1])
    assert [item["instructions"] for item in payload] == [context.prompt for _, context in contexts]


@pytest.mark.parametrize("status", [400, 401, 403, 404, 500])
def test_http_failure_does_not_split_or_repeat_request(engine, status):
    populate(engine)
    adapter = adapter_for(engine, lambda request: httpx.Response(status))
    try:
        engine._perform_batch(adapter, take(engine, adapter))
        assert engine.metrics["api_http_requests"] == 1
        assert engine.metrics["batch_fallbacks"] == 0
        assert not engine.active_requests
        assert not any(row["translated"] for row in engine.rows)
    finally:
        adapter.close()


def test_batch_rate_limit_exhausts_each_item_after_two_retries(engine):
    now = [0.0]
    engine.api_limiter = ApiLimiter(clock=lambda: now[0])
    populate(engine)
    adapter = adapter_for(engine, lambda request: httpx.Response(429))
    try:
        for stamp in (0, 30, 90):
            now[0] = stamp
            engine._perform_batch(adapter, take(engine, adapter))
        assert engine.metrics["api_http_requests"] == 3
        assert all(row.get("final_failed") for row in engine.rows)
        assert not engine.jobs
        assert not engine.metrics["batch_fallbacks"]
    finally:
        adapter.close()


def test_term_failure_remains_review_candidate_without_fallback(engine):
    from umaocr.glossary import Term

    populate(engine)
    key = next(iter(engine.jobs))
    job = engine.jobs[key]
    engine.jobs[key] = replace(job, context=replace(job.context, terms=(Term("文章", "强制术语", "test"),)))
    adapter = adapter_for(engine, valid_batch)
    try:
        engine._perform_batch(adapter, take(engine, adapter))
        assert engine.rows[0]["source"] == "术语待核对"
        assert engine.rows[0]["translated"]
        assert engine.cache.lookup(job.text, key) is None
        assert not engine.metrics["batch_fallbacks"]
        assert all(row["translated"] for row in engine.rows[1:])
    finally:
        adapter.close()


def test_normal_network_error_never_becomes_format_retry(engine):
    populate(engine)

    def handler(request):
        raise httpx.ReadTimeout("mock timeout")

    adapter = adapter_for(engine, handler)
    try:
        engine._perform_batch(adapter, take(engine, adapter))
        assert not engine.metrics["batch_fallbacks"]
        assert all(row.get("final_failed") for row in engine.rows)
        assert engine.metrics["api_http_requests"] == 1
    finally:
        adapter.close()


def test_batch_toggle_during_request_preserves_display_and_rejects_old_cache(engine):
    populate(engine)
    selected = None

    def handler(request):
        engine._set_api_advanced(validate_advanced({"batch_enabled": False}))
        return valid_batch(request)

    adapter = adapter_for(engine, handler)
    try:
        selected = take(engine, adapter)
        engine._perform_batch(adapter, selected)
        assert all(not row["translated"] for row in engine.rows)
        assert all(engine.cache.lookup(job.text, key) is None for key, job in selected)
        assert len(engine.jobs) == 3
    finally:
        adapter.close()


def test_two_batches_share_parallel_slots_and_request_interval(engine):
    now, starts = [0.0], []
    release = threading.Event()
    engine.api_limiter = ApiLimiter(clock=lambda: now[0])
    engine._set_api_advanced(validate_advanced({"concurrency": 2, "request_interval_seconds": 1.5}))

    def handler(request):
        starts.append(now[0])
        assert release.wait(4)
        return valid_batch(request)

    adapter = adapter_for(engine, handler)
    engine.translator_factory = lambda settings, timeout: adapter
    populate(engine, [f"文章{i}" for i in range(8)])
    engine.model_state = "unloaded"
    engine.request_model("load")
    thread = threading.Thread(target=engine._translation_loop)
    engine.threads.append(thread)
    thread.start()
    try:
        wait(lambda: len(starts) == 1)
        now[0] = 1.4
        time.sleep(.08)
        assert len(starts) == 1
        now[0] = 1.5
        wait(lambda: len(starts) == 2)
        assert engine.api_limiter._state(adapter.scope)["active"] == 2
        release.set()
        wait(lambda: all(row["translated"] for row in engine.rows))
        assert starts == [0, 1.5]
        assert engine.metrics["api_http_requests"] == 2
    finally:
        release.set()


def test_shutdown_drains_one_batch_and_releases_slot(engine):
    populate(engine)
    started = threading.Event()

    def handler(request):
        started.set()
        assert engine.stop.wait(4)
        return valid_batch(request)

    adapter = adapter_for(engine, handler)
    selected = take(engine, adapter)
    thread = threading.Thread(target=engine._perform_batch, args=(adapter, selected))
    engine.threads.append(thread)
    thread.start()
    assert started.wait(2)
    try:
        assert engine.shutdown()["worker_threads_stopped"]
        assert not engine.active_requests
        assert engine.api_limiter._state(adapter.scope)["active"] == 0
    finally:
        adapter.close()


def test_old_batch_cleanup_cannot_remove_new_request_with_same_key(engine):
    populate(engine)
    selected = None
    replacement = 10000

    def handler(request):
        with engine.lock:
            engine.inflight_requests[selected[0][0]] = replacement
        return valid_batch(request)

    adapter = adapter_for(engine, handler)
    try:
        selected = take(engine, adapter)
        engine._perform_batch(adapter, selected)
        key, job = selected[0]
        assert engine.inflight_requests[key] == replacement
        assert not engine.rows[0]["translated"]
        assert engine.cache.lookup(job.text, key) is None
        assert all(row["translated"] for row in engine.rows[1:])
    finally:
        adapter.close()
