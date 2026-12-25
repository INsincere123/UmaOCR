import json
import shutil
from types import SimpleNamespace

import httpx
import pytest

from umaocr.api_limits import ApiDeferred
from umaocr.api_translation import DEFAULT_API, ApiAdapter
from umaocr.core import ROOT, Region, TextLine, load_settings
from umaocr.engine import Engine
from umaocr.performance import Performance, network_request
from umaocr.translation import LlamaAdapter


@pytest.fixture
def engine(tmp_path):
    (tmp_path / "config").mkdir()
    shutil.copy(ROOT / "config/development.yaml", tmp_path / "config")
    for name, content in (("menu_ja_zh.json", {"entries": {"戻る": "返回"}}),
                          ("glossary_ja_zh.json", {"entries": []})):
        (tmp_path / "config" / name).write_text(json.dumps(content), encoding="utf-8")
    config = load_settings(tmp_path)
    now = [100.0]
    instance = Engine(config, lambda event: None, root=tmp_path, clock=lambda: now[0])
    instance.online, instance.digest = True, "test-model"
    instance.test_now = now
    instance.set_region(Region("one", (0, 0, 800, 600), (0, 0, 600, 300)))
    yield instance
    instance.shutdown()


def accept(engine, *texts, page=False):
    engine.accept_ocr(engine.session, [TextLine(text, 1, (0, i * 60, 300, i * 60 + 25))
                                     for i, text in enumerate(texts)],
                      engine.clock() - .1, 20, page_changed=page)


def take(engine):
    key, pending = engine.jobs.popitem(last=False)
    engine.inflight.add(key)
    engine.inflight_requests[key] = pending.request_id
    engine.active_requests[pending.request_id] = pending
    return key, pending


def test_summary_skips_unchanged_data_and_snapshots_are_independent():
    perf = Performance()
    revision, report = perf.summary()
    assert report["completed"] == 0
    assert perf.summary(revision) == (revision, None)
    identity = perf.begin()
    perf.duration(identity, "ocr_execution_ms", 5)
    perf.finish(identity, "success")
    revision, report = perf.summary(revision)
    full = perf.snapshot()
    assert report == {key: value for key, value in full.items() if key != "records"}
    full["records"][0]["durations"].clear()
    assert perf.snapshot()["records"][0]["durations"] == {"ocr_execution_ms": 5}
    perf.clear()
    assert perf.summary(revision)[1]["completed"] == 0


def test_bounded_storage_clear_and_no_success_before_ui():
    now = [1.0]
    perf = Performance(lambda: now[0], capacity=3)
    for _ in range(12):
        identity = perf.begin(detected=0, ocr=.2)
        perf.mark(identity, "ready", .3)
        now[0] += 1
        with perf.bind([identity]), network_request():
            now[0] += .1
        perf.mark(identity, "result")
        perf.ui_applied([identity, identity])
    report = perf.snapshot()
    assert report["completed"] == 3 and report["active"] == 0
    assert report["outcomes_since_clear"] == {"success": 12}
    assert report["stages"]["request_ms"]["count"] == 3
    assert all(value >= 0 for record in report["records"] for value in record["durations"].values())
    identity = perf.begin()
    perf.ui_applied([identity])
    assert perf.exists(identity)
    perf.clear()
    assert perf.snapshot()["completed"] == 0
    assert perf.begin() > identity  # A queued old UI event cannot acknowledge a new trace.


@pytest.mark.parametrize("backend", ["api", "local"])
def test_actual_adapter_request_and_ui_ack_are_separate(engine, backend):
    def handle(request):
        engine.test_now[0] += .4
        return httpx.Response(200, json={"choices": [{"message": {"content": "新的译文"}, "finish_reason": "stop"}]})

    if backend == "api":
        engine._commit_backend(("api", DEFAULT_API, None, False, False))
        engine.online = True
        adapter = ApiAdapter(engine.config["translation"], key="test-key", transport=httpx.MockTransport(handle))
        adapter.connect()
    else:
        adapter = LlamaAdapter(engine.config["translation"], transport=httpx.MockTransport(handle))
    try:
        accept(engine, "新しい文章")
        engine.test_now[0] += .2
        engine._perform_translation(adapter, *take(engine))
        assert engine.rows[0]["translated"] == "新的译文"
        assert engine.performance.snapshot()["completed"] == 0
        engine.test_now[0] += .05
        engine.acknowledge_performance(engine.snapshot()["rows"])
        report = engine.performance.snapshot()
        assert report["outcomes_since_clear"] == {"success": 1}
        durations = report["records"][0]["durations"]
        assert durations["request_ms"] == pytest.approx(400)
        assert durations["queue_ms"] == pytest.approx(200)
        assert durations["ui_apply_ms"] == pytest.approx(50)
        assert durations["end_to_end_ms"] == pytest.approx(750)
        assert report["first_ui_per_change"]["count"] == 1
    finally:
        adapter.close()


def test_cache_and_expired_events_do_not_become_model_success(engine):
    accept(engine, "戻る")
    engine.acknowledge_performance(engine.snapshot()["rows"])
    report = engine.performance.snapshot()
    assert "cache" in report["groups"] and "request_ms" not in report["stages"]
    accept(engine, "旧文章", page=True)
    obsolete = engine.snapshot()
    accept(engine, "新文章", page=True)
    engine.acknowledge_performance(obsolete["rows"])
    assert engine.performance.snapshot()["outcomes_since_clear"]["expired"] >= 1


def test_deferred_retry_and_error_are_not_success_samples(engine):
    accept(engine, "新しい文章")
    key, pending = take(engine)

    def deferred(*args, **kwargs):
        raise ApiDeferred("test", rate_limited=True)

    engine._perform_translation(SimpleNamespace(supports_context=True, translate=deferred), key, pending)
    assert engine.performance.snapshot()["outcomes_since_clear"] == {"deferred": 1}

    def failed(*args, **kwargs):
        raise RuntimeError("failure")

    engine._perform_translation(SimpleNamespace(supports_context=True, translate=failed), *take(engine))
    report = engine.performance.snapshot()
    assert report["outcomes_since_clear"] == {"deferred": 1, "failed": 1}
    assert not any(report["groups"].values())


def test_batch_counts_one_http_request_and_two_visible_results(engine):
    engine._commit_backend(("api", DEFAULT_API, None, False, False))
    engine.online = True
    accept(engine, "一番目の文章", "二番目の文章")
    key, pending = take(engine)

    def handle(request):
        prompt = json.loads(request.content)["messages"][0]["content"]
        items = json.loads(prompt.split("\n", 1)[1])
        engine.test_now[0] += .3
        content = json.dumps([{"id": item["id"], "translation": f"第{i}个译文"} for i, item in enumerate(items)])
        return httpx.Response(200, json={"choices": [{"message": {"content": content}, "finish_reason": "stop"}]})

    adapter = ApiAdapter(engine.config["translation"], key="mock", transport=httpx.MockTransport(handle))
    try:
        adapter.connect()
        selected = engine._take_batch(key, pending, adapter)
        assert len(selected) == 2
        engine._perform_batch(adapter, selected)
        engine.acknowledge_performance(engine.snapshot()["rows"])
        report = engine.performance.snapshot()
        assert report["stages"]["request_ms"]["count"] == 1
        assert report["outcomes_since_clear"] == {"success": 2}
        assert report["first_ui_per_change"]["count"] == 1
    finally:
        adapter.close()


def test_manual_and_automatic_categories(engine):
    accept(engine, "新しい文章")
    key, pending = take(engine)
    translator = SimpleNamespace(supports_context=True, translate=lambda *a, **k: "首次译文")
    engine._perform_translation(translator, key, pending)
    engine.acknowledge_performance(engine.snapshot()["rows"])
    assert "automatic" in engine.performance.snapshot()["groups"]
    row = engine.rows[0]
    request = engine.request_retranslation(row["id"], row["text_version"])
    engine._perform_translation(SimpleNamespace(supports_context=True, translate=lambda *a, **k: "完整的新译文"),
                                *engine.manual_jobs.pop(request))
    engine.acknowledge_performance(engine.snapshot()["rows"])
    assert "manual" in engine.performance.snapshot()["groups"]


def test_report_allowlist_excludes_text_urls_credentials_and_paths(tmp_path):
    perf = Performance()
    perf.sample("term_match_ms", .01)
    path = tmp_path / "report.json"
    config = {"translation": {"api": {"base_url": "secret-url", "key": "secret-key"},
                              "model": "private/path", "prompt_prefix": "secret-prompt"}}
    perf.export(path, config)
    text = path.read_text(encoding="utf-8")
    assert not any(secret in text for secret in ("secret-url", "secret-key", "private/path", "secret-prompt"))
    assert json.loads(text)["stages"]["term_match_ms"]["count"] == 1


def test_failed_index_build_preserves_active_snapshot_and_context(engine, monkeypatch):
    from umaocr import engine as module

    accept(engine, "新しい文章")
    old = (engine.policy, engine.dictionary_snapshot, engine.dependency_index)
    pending = next(iter(engine.jobs.values()))
    context = pending.context

    def broken(snapshot):
        raise RuntimeError("simulated index build failure")

    monkeypatch.setattr(module, "DependencyIndex", broken)
    with pytest.raises(RuntimeError, match="index build failure"):
        engine.update_translation()
    assert all(current is previous for current, previous in zip(
        (engine.policy, engine.dictionary_snapshot, engine.dependency_index), old))
    assert engine._context_current(pending.text, context)
    assert pending.context is context


def test_page_changes_during_http_cannot_acknowledge_old_result(engine):
    accept(engine, "古い文章")
    key, pending = take(engine)

    def handle(request):
        engine.test_now[0] += .2
        accept(engine, "新しいページ", page=True)
        return httpx.Response(200, json={"choices": [{"message": {"content": "过期的译文"}, "finish_reason": "stop"}]})

    adapter = LlamaAdapter(engine.config["translation"], transport=httpx.MockTransport(handle))
    try:
        engine._perform_translation(adapter, key, pending)
        engine.acknowledge_performance(engine.snapshot()["rows"])
        report = engine.performance.snapshot()
        assert report["stages"]["request_ms"]["count"] == 1
        assert report["outcomes_since_clear"] == {"expired": 1}
        assert not report["first_ui_per_change"]["count"]
        assert not engine.rows[0]["translated"]
    finally:
        adapter.close()


def test_out_of_order_api_results_keep_independent_traces(engine):
    engine._commit_backend(("api", DEFAULT_API, None, False, False))
    engine.online = True
    accept(engine, "最初の文章", "次の文章")
    first, second = take(engine), take(engine)

    def handle(request):
        engine.test_now[0] += .1
        return httpx.Response(200, json={"choices": [{"message": {"content": "对应的译文"}, "finish_reason": "stop"}]})

    adapter = ApiAdapter(engine.config["translation"], key="mock", transport=httpx.MockTransport(handle))
    try:
        adapter.connect()
        engine._perform_translation(adapter, *second)
        engine.acknowledge_performance(engine.snapshot()["rows"])
        report = engine.performance.snapshot()
        assert report["completed"] == 1 and report["first_ui_per_change"]["count"] == 1
        assert not engine.rows[0]["translated"] and engine.rows[1]["translated"]
        engine._perform_translation(adapter, *first)
        engine.acknowledge_performance(engine.snapshot()["rows"])
        report = engine.performance.snapshot()
        assert report["completed"] == 2 and report["first_ui_per_change"]["count"] == 1
        assert report["stages"]["request_ms"]["count"] == 2
    finally:
        adapter.close()
