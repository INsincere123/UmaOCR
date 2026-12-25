import json
import shutil
import threading
import time
from types import SimpleNamespace

import httpx
import pytest

from umaocr.api_limits import ApiDeferred
from umaocr.core import ROOT, Region, TextLine, load_settings
from umaocr.engine import Engine


@pytest.fixture
def engine(tmp_path):
    (tmp_path / "config").mkdir()
    shutil.copy(ROOT / "config/development.yaml", tmp_path / "config")
    (tmp_path / "config/menu_ja_zh.json").write_text(
        json.dumps({"entries": {"ホーム": "主页"}}), encoding="utf-8")
    (tmp_path / "config/glossary_ja_zh.json").write_text(json.dumps({"entries": [
        {"ja": "スキル", "zh": "技能", "category": "基础", "sources": [{"review": "测试"}]},
        {"ja": "先行", "zh": "先行", "category": "跑法", "match": "exact", "sources": [{"review": "测试"}]},
    ]}), encoding="utf-8")
    settings = load_settings(tmp_path)
    now = [10.0]
    instance = Engine(settings, lambda event: None, root=tmp_path, clock=lambda: now[0])
    instance.online, instance.digest, instance.model_state = True, "digest", "loaded"
    instance.test_now = now
    instance.set_region(Region("one", (0, 0, 800, 600), (0, 0, 600, 300)))
    accept(instance, "新しい文章", "別の文章")
    yield instance
    instance.shutdown()


def accept(engine, *texts, page_changed=False):
    engine.accept_ocr(engine.session, [TextLine(text, 1, (0, i * 60, 300, i * 60 + 25))
                                     for i, text in enumerate(texts)],
                      engine.clock(), 1, page_changed=page_changed)
    engine.test_now[0] += 1


def seed(engine, row, value="旧译文"):
    engine.complete_translation(row["key"], row["text"], result=value)


def start(engine, index=0):
    row = engine.rows[index]
    identity = engine.request_retranslation(row["id"], row["text_version"])
    return engine.manual_jobs.pop(identity)


def record(engine, index=0):
    row = engine.rows[index]
    return engine.retranslations[(row["id"], row["text_version"])]


def finish(engine, key, job, value="新译文"):
    seen = []
    def translate(text, context):
        seen.append((text, context))
        return value
    engine._perform_translation(SimpleNamespace(supports_context=True, translate=translate), key, job)
    return seen


def test_manual_echo_keeps_old_translation_and_is_not_a_candidate(engine):
    row = engine.rows[0]
    seed(engine, row, "原有有效译文")
    key, pending = start(engine)
    finish(engine, key, pending, pending.context.prompt)
    assert row["translated"] == "原有有效译文"
    assert record(engine)["new_translation"] == ""
    assert "复述了提示指令" in record(engine)["status"]
    assert engine.cache.lookup(row["text"], key)[0] == "原有有效译文"


def test_bypasses_cache_and_only_replaces_selected_row(engine):
    row, other = engine.rows
    seed(engine, row)
    other_job = engine.jobs[other["key"]]
    key, job = start(engine)
    assert row["translated"] == "旧译文"
    assert record(engine)["busy"]
    assert finish(engine, key, job) == [(row["text"], job.context)]
    assert row["translated"] == "新译文"
    assert engine.cache.lookup(row["text"], key)[0] == "新译文"
    assert engine.jobs[other["key"]] == other_job and not other["translated"]
    assert record(engine)["old_translation"] == "旧译文"
    assert not record(engine)["busy"]


def test_duplicate_click_blocked_and_identical_result_succeeds(engine):
    seed(engine, engine.rows[0])
    key, job = start(engine)
    with pytest.raises(RuntimeError, match="正在重译"):
        engine.request_retranslation(engine.rows[0]["id"], 1)
    finish(engine, key, job, "旧译文")
    assert record(engine)["status"] == "译文未变化"
    key, job = start(engine)
    finish(engine, key, job, "另一个译文")
    assert record(engine)["old_translation"] == "旧译文"
    assert len(engine.retranslations) == 1


@pytest.mark.parametrize("value", ["", "   "])
def test_empty_result_preserves_successful_translation_and_cache(engine, value):
    row = engine.rows[0]
    seed(engine, row)
    key, job = start(engine)
    finish(engine, key, job, value)
    assert row["translated"] == engine.cache.lookup(row["text"], key)[0] == "旧译文"
    assert "重译失败" in record(engine)["status"]


def test_failure_keeps_old_translation_and_can_retry(engine):
    row = engine.rows[0]
    seed(engine, row)
    key, job = start(engine)
    def fail(text):
        raise RuntimeError("模拟输出截断")
    engine._perform_translation(SimpleNamespace(translate=fail), key, job)
    assert row["translated"] == "旧译文"
    assert "模拟输出截断" in record(engine)["status"]
    assert not engine.retranslation_reason(row)


@pytest.mark.parametrize("text", ["ホーム", "先行", "新しい文章"])
def test_dictionary_and_manual_correction_stay_authoritative(engine, text):
    accept(engine, text, page_changed=True)
    row = engine.rows[0]
    if text == "新しい文章":
        engine.correct(text, "人工译文")
    original = row["translated"]
    key, job = start(engine)
    finish(engine, key, job, "先行" if text == "先行" else "模型候选")
    assert row["translated"] == original
    assert record(engine)["new_translation"]
    assert "候选" in record(engine)["status"]
    assert engine._lookup(text, key)[0] == original


def test_correction_added_while_request_runs_wins(engine):
    seed(engine, engine.rows[0])
    key, job = start(engine)
    engine.correct(job.text, "人工新译文")
    finish(engine, key, job)
    assert engine.rows[0]["translated"] == "人工新译文"
    assert record(engine)["new_translation"] == "新译文"


def test_missing_terms_keeps_original_cache(engine):
    accept(engine, "スキルを獲得", page_changed=True)
    row = engine.rows[0]
    seed(engine, row, "获得技能")
    key, job = start(engine)
    finish(engine, key, job, "获得能力")
    assert row["translated"] == engine.cache.lookup(job.text, key)[0] == "获得技能"
    assert "术语待核对" in record(engine)["status"]


@pytest.mark.parametrize("invalidate", ["page", "text", "refresh", "pause", "unload", "suspend", "dictionary", "stop"])
def test_stale_results_never_update_rows_record_or_cache(engine, invalidate):
    row = engine.rows[0]
    seed(engine, row)
    key, job = start(engine)
    if invalidate == "page":
        accept(engine, "次のページ", page_changed=True)
    elif invalidate == "text":
        accept(engine, "違う本文")
    elif invalidate == "refresh":
        engine.refresh()
    elif invalidate == "pause":
        engine.set_running(False)
    elif invalidate == "unload":
        engine.request_model("unload")
    elif invalidate == "suspend":
        engine.suspend_capture(True)
    elif invalidate == "dictionary":
        engine.text_revisions[job.text] = 1
    else:
        engine.stop.set()
    engine._complete_retranslation(key, job, result="过期结果")
    engine._prune_retranslations()
    assert not engine.retranslations
    assert all(item["translated"] != "过期结果" for item in engine.rows)
    assert engine.cache.lookup(job.text, key)[0] == "旧译文"


def test_old_normal_result_cannot_overwrite_manual_cache(engine):
    row = engine.rows[0]
    normal = engine.jobs[row["key"]]
    seed(engine, row)
    key, job = start(engine)
    finish(engine, key, job)
    engine.complete_translation(key, row["text"], result="更早的普通请求", context=normal.context,
                                write_generation=normal.write_generation)
    assert engine.cache.lookup(row["text"], key)[0] == row["translated"] == "新译文"


def test_normal_job_queued_during_manual_request_cannot_overwrite_its_result(engine):
    row = engine.rows[0]
    seed(engine, row)
    key, manual = start(engine)
    engine._queue_translation(key, row["text"])
    normal = engine.jobs.pop(key)
    finish(engine, key, manual)
    engine.complete_translation(key, row["text"], result="过时普通结果", context=normal.context,
                                write_generation=normal.write_generation)
    assert engine.cache.lookup(row["text"], key)[0] == "新译文"


def test_duplicate_text_rows_retranslate_independently_and_newest_cache_wins(engine):
    accept(engine, "新しい文章", "新しい文章", page_changed=True)
    seed(engine, engine.rows[0])
    key, older = start(engine, 0)
    _, newer = start(engine, 1)
    finish(engine, key, newer, "后请求结果")
    finish(engine, key, older, "先请求结果")
    assert [row["translated"] for row in engine.rows] == ["先请求结果", "后请求结果"]
    assert engine.cache.lookup(older.text, key)[0] == "后请求结果"


def test_manual_rate_limit_retry_is_bounded_and_identity_is_retained(engine):
    seed(engine, engine.rows[0])
    key, job = start(engine)
    def limited(text):
        raise ApiDeferred("限流", rate_limited=True)
    adapter = SimpleNamespace(translate=limited)
    for attempt in range(3):
        engine._perform_translation(adapter, key, job)
        if attempt < 2:
            key, job = engine.manual_jobs.pop(job.request_id)
            assert job.rate_limit_retries == attempt + 1
    assert not record(engine)["busy"] and not engine.manual_jobs
    assert "两次" in record(engine)["status"]
    assert engine.rows[0]["translated"] == "旧译文"


@pytest.mark.parametrize("state,expected", [("offline", "加载"), ("suspended", "暂挂"),
                                            ("low", "待确认")])
def test_unavailable_states_do_not_enqueue_or_load(engine, state, expected):
    row = engine.rows[0]
    if state == "offline":
        engine.online = False
    elif state == "suspended":
        engine.suspended = True
    else:
        row["low_confidence"] = True
    with pytest.raises(RuntimeError, match=expected):
        engine.request_retranslation(row["id"], row["text_version"])
    assert not engine.manual_jobs and engine.model_commands.empty()


def test_explicit_retranslation_survives_geometry_change(engine):
    row = engine.rows[0]
    seed(engine, row)
    assert not engine.retranslation_reason(row)
    key, pending = start(engine)
    row["box"] = tuple(value + 1 for value in row["box"])
    assert finish(engine, key, pending) == [(row["text"], pending.context)]
    assert row["translated"] == "新译文"


def wait(predicate):
    deadline = time.monotonic() + 4
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(.01)
    raise AssertionError("translation worker did not reach expected state")


def launch(engine, factory):
    engine.translator_factory = factory
    engine.model_state = "unloaded"
    thread = threading.Thread(target=engine._translation_loop)
    engine.threads.append(thread)
    thread.start()
    engine.request_model("load")
    wait(lambda: engine.online and engine.model_state == "loaded")


def test_single_slot_local_worker_runs_manual_jobs_serially_off_caller_thread(engine):
    engine.config["translation"]["local_concurrency"] = 1
    for row in engine.rows:
        seed(engine, row)
    entered, release = threading.Event(), threading.Event()
    calls, threads = [], []
    def translate(text):
        threads.append(threading.get_ident())
        calls.append(text)
        entered.set()
        assert release.wait(4)
        return "本地新译文"
    adapter = SimpleNamespace(connect=lambda: "digest", close=lambda: None, translate=translate)
    launch(engine, lambda *a, **k: adapter)
    try:
        for row in engine.rows:
            engine.request_retranslation(row["id"], row["text_version"])
        assert entered.wait(2)
        assert len(engine.active_requests) == 1 and len(engine.manual_jobs) == 1
        assert all(row["translated"] == "旧译文" for row in engine.rows)
        release.set()
        wait(lambda: all(row["translated"] == "本地新译文" for row in engine.rows))
        assert calls == [row["text"] for row in engine.rows]
        assert all(identity != threading.get_ident() for identity in threads)
    finally:
        release.set()


def prepare_api(engine, handle, now, concurrency=1, interval=0):
    from umaocr.api_limits import ApiLimiter
    from umaocr.api_translation import DEFAULT_API, ApiAdapter

    engine.api_limiter = ApiLimiter(clock=lambda: now[0])
    engine._commit_backend(("api", DEFAULT_API, None, True, False,
                            {"concurrency": concurrency, "request_interval_seconds": interval}))
    for row in engine.rows:
        seed(engine, row)
    launch(engine, lambda settings, timeout: ApiAdapter(settings, timeout, key="mock-key",
                                                       transport=httpx.MockTransport(handle)))


def response(content="API新译文", reason="stop"):
    return httpx.Response(200, json={"choices": [{"message": {"content": content}, "finish_reason": reason}]})


def test_manual_api_jobs_share_concurrency_interval_and_complete_out_of_order(engine):
    now, calls = [0.0], []
    releases = [threading.Event(), threading.Event()]
    lock = threading.Lock()
    def handle(request):
        with lock:
            index = len(calls)
            calls.append((now[0], json.loads(request.content)))
        assert releases[index].wait(4)
        return response(f"译文{index}")
    prepare_api(engine, handle, now, concurrency=2, interval=1.5)
    try:
        for row in engine.rows:
            engine.request_retranslation(row["id"], row["text_version"])
        wait(lambda: len(calls) == 1)
        now[0] = 1.4
        time.sleep(.1)
        assert len(calls) == 1
        now[0] = 1.5
        wait(lambda: len(calls) == 2)
        assert len(engine.active_requests) == 2
        releases[1].set()
        wait(lambda: engine.rows[1]["translated"] == "译文1")
        assert engine.rows[0]["translated"] == "旧译文"
        releases[0].set()
        wait(lambda: engine.rows[0]["translated"] == "译文0")
        assert [entry[0] for entry in calls] == [0, 1.5]
        assert all(body["stream"] is False for _, body in calls)
    finally:
        for release in releases:
            release.set()


def test_manual_429_cools_entire_queue_and_shutdown_stays_responsive(engine):
    now, calls = [0.0], []
    def handle(request):
        calls.append(now[0])
        return httpx.Response(429, headers={"Retry-After": "3600"}) if len(calls) == 1 else response()
    prepare_api(engine, handle, now)
    for row in engine.rows:
        engine.request_retranslation(row["id"], row["text_version"])
    wait(lambda: len(calls) == 1 and len(engine.manual_jobs) == 2)
    assert engine.api_limiter.remaining(engine.translator.scope) == 3600
    assert all(row["translated"] == "旧译文" for row in engine.rows)
    now[0] = 3600
    wait(lambda: all(row["translated"] == "API新译文" for row in engine.rows))
    key, job = start(engine)
    engine.manual_jobs[job.request_id] = (key, job)
    engine.api_limiter.limited(engine.translator.scope, "test", 3600)
    begun = time.monotonic()
    report = engine.shutdown()
    assert report["worker_threads_stopped"] and time.monotonic() - begun < 1


def test_truncated_mock_http_response_preserves_old_cache(engine):
    prepare_api(engine, lambda request: response("不完整", "length"), [0.0])
    row = engine.rows[0]
    engine.request_retranslation(row["id"], row["text_version"])
    wait(lambda: not record(engine)["busy"])
    assert "截断" in record(engine)["status"]
    assert row["translated"] == engine.cache.lookup(row["text"], row["key"])[0] == "旧译文"


def test_failed_manual_request_for_untranslated_row_does_not_auto_retry(engine):
    key, job = start(engine)
    engine._complete_retranslation(key, job, error=RuntimeError("失败"))
    engine._refresh_jobs()
    assert key not in engine.jobs and not engine.manual_jobs
    assert not engine.rows[0]["translated"]
    assert not record(engine)["busy"]


def test_dictionary_change_invalidates_only_dependent_manual_request(engine):
    accept(engine, "スキルを獲得", "別の文章", page_changed=True)
    seed(engine, engine.rows[0], "获得技能")
    seed(engine, engine.rows[1])
    key, affected = start(engine, 0)
    other_key, unaffected = start(engine, 1)
    engine.edit_dictionary("terms", "save", "スキル", {"ja": "スキル", "zh": "能力"},
                           engine.dictionaries.revision())
    engine._complete_retranslation(key, affected, result="获得技能")
    assert (engine.rows[0]["id"], engine.rows[0]["text_version"]) not in engine.retranslations
    finish(engine, other_key, unaffected)
    assert engine.rows[1]["translated"] == "新译文"
    assert not engine.rows[0]["translated"]


def test_late_old_request_does_not_remove_new_manual_request(engine):
    seed(engine, engine.rows[0])
    key, old = start(engine)
    engine.refresh()
    key, current = start(engine)
    engine.manual_jobs[current.request_id] = (key, current)
    assert not finish(engine, key, old)
    assert record(engine)["request_id"] == current.request_id
    assert current.request_id in engine.manual_jobs
    finish(engine, key, current)
    assert engine.rows[0]["translated"] == "新译文"
