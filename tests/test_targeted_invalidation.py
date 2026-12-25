import json
import shutil
import sqlite3
import threading
import time

import pytest

from umaocr.core import ROOT, TextLine, load_settings
from umaocr.dependencies import collect_dependencies
from umaocr.engine import Engine


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


@pytest.fixture
def engine(tmp_path):
    write(tmp_path / "config/menu_ja_zh.json", {"entries": {"ホーム": "主页"}})
    write(tmp_path / "config/glossary_ja_zh.json", {"entries": [
        {"ja": "スキル", "zh": "技能", "category": "基础", "sources": [{"review": "测试"}]},
        {"ja": "スキルPt", "zh": "技能点", "category": "基础", "sources": [{"review": "测试"}]},
        {"ja": "先行", "zh": "先行", "category": "跑法", "match": "exact", "sources": [{"review": "测试"}]},
    ]})
    shutil.copy(ROOT / "config/development.yaml", tmp_path / "config")
    config = load_settings(tmp_path)
    config["translation"]["mode"] = "umamusume"
    instance = Engine(config, lambda _: None, root=tmp_path)
    instance.online, instance.digest = True, "digest"
    yield instance
    instance.shutdown()


def accept(engine, *texts, page_changed=False):
    engine.accept_ocr(engine.session, [TextLine(text, 1, (0, index * 60, 300, index * 60 + 25)) for index, text in enumerate(texts)],
                      time.monotonic(), 1, page_changed=page_changed)


def edit(engine, ja, zh, **extras):
    engine.edit_dictionary("terms", "save", ja if any(row["ja"] == ja for row in engine.dictionaries.listing("terms")["rows"]) else None,
                           {"ja": ja, "zh": zh, **extras}, engine.dictionaries.revision())


def succeed(engine, text, translated):
    key = engine._translation_key(text)
    engine.complete_translation(key, text, result=translated, context=engine._translation_context(text))
    return key


def test_batch_corrections_deduplicate_and_respect_variable_limit(engine):
    cache = engine.cache
    cache.correct("一行", "人工译文")
    cache.correct("二行", "另一条修正")
    with cache.connection:
        cache.connection.execute("UPDATE corrections SET needs_review=1, reason=? WHERE original=?", ("检查", "一行"))
    cache.connection.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 1)
    records = cache.corrections_for([" 一行 ", "一行", "二行", "未修正"])
    assert list(records) == ["一行", "二行"]
    assert records["一行"]["reason"] == "检查" and records["一行"]["needs_review"]
    assert records["二行"]["translated"] == "另一条修正"


def test_change_only_one_cache_and_live_row_preserves_other_jobs(engine):
    accept(engine, "スキルを獲得", "関係ない文章", "別の文章")
    affected = succeed(engine, "スキルを獲得", "获得技能")
    unrelated = succeed(engine, "関係ない文章", "无关句子")
    pending_key = engine.rows[2]["key"]
    pending_id = engine.jobs[pending_key].request_id
    ids, boxes = [row["id"] for row in engine.rows], [row["box"] for row in engine.rows]
    session, version, page, calls = engine.session, engine.version, engine.page_generation, engine.metrics["ocr_calls"]
    old_event = engine.snapshot()
    edit(engine, "スキル", "能力")
    assert (engine.session, engine.version, engine.page_generation, engine.metrics["ocr_calls"]) == (session, version, page, calls)
    assert [row["id"] for row in engine.rows] == ids and [row["box"] for row in engine.rows] == boxes
    assert not engine.rows[0]["translated"] and engine.rows[1]["translated"] == "无关句子"
    assert engine.jobs[pending_key].request_id == pending_id
    assert engine.cache.lookup("スキルを獲得", affected) is None
    assert engine.cache.lookup("関係ない文章", unrelated)[0] == "无关句子"
    assert not engine.current(old_event)


def test_empty_dependencies_new_term_and_prompt_truncation(engine):
    text = "新用語が来た"
    key = succeed(engine, text, "一个新词来了")
    metadata = engine.cache.connection.execute("SELECT dependencies,complete FROM translation_metadata WHERE key=?", (key,)).fetchone()
    assert metadata == ("[]", 1)
    edit(engine, "別用語", "其他词")
    assert engine._translation_key(text) == key and engine.cache.lookup(text, key)
    edit(engine, "新用語", "新词")
    assert engine._translation_key(text) != key and engine.cache.lookup(text, key) is None
    for index in range(12):
        edit(engine, f"固有用語{index:02}", f"词条{index}")
    long_text = "、".join(f"固有用語{index:02}" for index in range(12))
    context = engine._translation_context(long_text)
    assert len(context.terms) <= 8 and len(context.dependencies.entries) == 12
    old = succeed(engine, long_text, "、".join(term.zh for term in context.terms))
    edit(engine, "固有用語11", "最后一个词")
    assert engine.cache.lookup(long_text, old) is None


def test_overlap_aliases_exact_rules_metadata_and_general_mode(engine):
    context = engine._translation_context("スキルPtが増えた")
    assert [term.ja for term in context.terms] == ["スキルPt"]
    assert {item[1] for item in context.dependencies.entries} == {"スキル", "スキルPt"}
    key = succeed(engine, context.text, "技能点增加了")
    edit(engine, "スキル", "技能", category="另一个类别")
    assert engine._translation_key(context.text) == key
    assert engine.cache.lookup(context.text, key)
    edit(engine, "スキル", "能力")
    assert engine.cache.lookup(context.text, key) is None
    unrelated = succeed(engine, "先行きが不安", "担心将来")
    edit(engine, "先行", "前列", match="exact", aliases=["逃げ"])
    assert engine.cache.lookup("先行きが不安", unrelated)
    alias_text = "逃げ"
    old = engine._translation_key(alias_text)
    engine.edit_dictionary("terms", "save", "先行", {"ja": "先行", "zh": "前列", "match": "exact", "aliases": []}, engine.dictionaries.revision())
    assert engine._translation_key(alias_text) != old
    engine.update_translation("general")
    key = succeed(engine, "スキルPtが増えた", "技能点增加了")
    accept(engine, "スキルPtが増えた")
    old_row = dict(engine.rows[0])
    edit(engine, "スキルPt", "点数")
    assert engine.rows[0]["key"] == old_row["key"] == key and engine.rows[0]["translated"] == old_row["translated"]
    assert engine.cache.lookup("スキルPtが増えた", key)


def test_menu_added_removed_and_priority_across_modes(engine):
    text = "新メニュー"
    for mode in ("umamusume", "general"):
        engine.update_translation(mode)
        succeed(engine, text, "旧自动译文")
    before = engine.cache.connection.execute("SELECT key FROM translations WHERE key LIKE 'v3:%'").fetchall()
    engine.edit_dictionary("menu", "save", None, {"ja": text, "zh": "新菜单"}, engine.dictionaries.revision())
    for (key,) in before:
        assert engine.cache.connection.execute("SELECT 1 FROM translations WHERE key=?", (key,)).fetchone() is None
    for mode in ("umamusume", "general"):
        engine.update_translation(mode)
        accept(engine, text)
        assert engine.rows[0]["translated"] == "新菜单" and engine.rows[0]["source"] == "菜单词典"
    engine.correct(text, "人工菜单")
    engine.edit_dictionary("menu", "delete", text, None, engine.dictionaries.revision())
    assert engine.rows[0]["translated"] == "人工菜单" and engine.rows[0]["source"] == "人工修正·待复核"


def test_aba_late_result_cannot_remove_same_key_replacement(engine):
    text = "スキルを獲得"
    accept(engine, text)
    key, old = engine.jobs.popitem()
    engine.inflight.add(key)
    engine.inflight_requests[key] = old.request_id
    engine.active_requests[old.request_id] = old
    edit(engine, "スキル", "能力")
    edit(engine, "スキル", "技能", category="基础")
    assert engine.rows[0]["key"] == key
    replacement = engine.jobs[key]
    assert replacement.request_id != old.request_id
    engine.inflight.add(key)
    engine.inflight_requests[key] = replacement.request_id
    engine.complete_translation(key, text, result="获得技能", context=old.context,
                                policy_generation=old.policy_generation)
    assert engine.inflight_requests[key] == replacement.request_id
    engine.complete_translation(key, text, result="获得技能", context=old.context,
                                policy_generation=old.policy_generation, request_id=old.request_id)
    assert not engine.rows[0]["translated"] and key in engine.inflight
    assert engine.cache.lookup(text, key) is None
    assert engine.inflight_requests[key] == replacement.request_id
    engine.complete_translation(key, text, result="获得技能", context=replacement.context,
                                policy_generation=replacement.policy_generation, request_id=replacement.request_id)
    assert engine.rows[0]["translated"] == "获得技能"


@pytest.mark.parametrize("damage", ["metadata", "index", "snapshot"])
def test_missing_dependencies_or_snapshot_expands_safely(engine, damage):
    first = succeed(engine, "スキルを獲得", "获得技能")
    second = succeed(engine, "普通の文章", "普通句子")
    engine.correct("普通の文章", "人工句子")
    if damage == "metadata":
        engine.cache.connection.execute("DELETE FROM translation_metadata WHERE key=?", (first,))
    elif damage == "index":
        engine.cache.connection.execute("DELETE FROM translation_dependencies WHERE cache_key=?", (first,))
    else:
        engine.cache.connection.execute("UPDATE dictionary_state SET snapshot='broken'")
    engine.cache.connection.commit()
    before = engine.cache.epoch
    engine.update_translation()
    assert engine.cache.epoch == before + 1
    assert engine.cache.connection.execute("SELECT count(*) FROM translations WHERE key LIKE 'v3:%'").fetchone()[0] == 0
    assert first not in engine.cache.memory and second not in engine.cache.memory
    assert engine.cache.correction("普通の文章")["translated"] == "人工句子"
    assert engine.cache.history_page("普通の文章")


def test_transaction_failure_restores_sql_memory_file_and_live_requests(engine):
    accept(engine, "スキルを獲得", "別の文章")
    key = succeed(engine, "スキルを獲得", "获得技能")
    engine.correct("スキルを獲得", "人工技能")
    previous = (engine.dictionary_snapshot, engine.policy, engine.cache.epoch, dict(engine.cache.memory), dict(engine.jobs))
    engine.cache.connection.execute("""CREATE TRIGGER fail_sync BEFORE INSERT ON dictionary_state
        BEGIN SELECT RAISE(ABORT,'sync failed'); END""")
    with pytest.raises(sqlite3.IntegrityError, match="sync failed"):
        edit(engine, "スキル", "能力")
    assert (engine.dictionary_snapshot, engine.policy, engine.cache.epoch, dict(engine.cache.memory), dict(engine.jobs)) == previous
    assert engine.cache.connection.execute("SELECT count(*) FROM translation_metadata WHERE key=?", (key,)).fetchone()[0] == 1
    assert not engine.cache.correction("スキルを獲得")["needs_review"]
    assert not engine.override_glossary.exists()


def test_restart_legacy_isolation_new_reuse_external_changes_and_cleanup(engine):
    from scripts.clear_translation_cache import clear_database

    legacy = engine.cache.key("古い文章", "digest", policy_version=engine.policy.identity)
    engine.cache.store(legacy, "古い文章", "旧记录")
    key = succeed(engine, "普通の文章", "可复用句子")
    engine.correct("人工原文", "人工译文")
    second = Engine(engine.config, lambda _: None, root=engine.root)
    second.digest = "digest"
    try:
        assert second._lookup("普通の文章", second._translation_key("普通の文章"))[0] == "可复用句子"
        assert second._lookup("古い文章", second._translation_key("古い文章")) is None
        assert second.cache.connection.execute("SELECT translated FROM translations WHERE key=?", (legacy,)).fetchone()[0] == "旧记录"
        write(second.override_glossary, {"entries": [{"ja": "普通", "zh": "平常"}]})
    finally:
        second.shutdown()
    third = Engine(engine.config, lambda _: None, root=engine.root)
    try:
        assert third.cache.connection.execute("SELECT 1 FROM translations WHERE key=?", (key,)).fetchone() is None
        history = third.cache.history_page("人工原文")
        dry = clear_database(third.root / "data/translations.sqlite3", dry_run=True)
        assert dry["automatic"] == 1
        clear_database(third.root / "data/translations.sqlite3")
        assert not third.cache.connection.execute("SELECT * FROM translation_metadata").fetchall()
        assert not third.cache.connection.execute("SELECT * FROM translation_dependencies").fetchall()
        assert third.cache.history_page("人工原文") == history
    finally:
        third.shutdown()


def test_no_database_keys_and_local_refresh_still_isolate_dependencies(engine):
    cache, engine.cache = engine.cache, None
    try:
        accept(engine, "スキルを獲得", "普通の文章")
        first, second = [row["key"] for row in engine.rows]
        write(engine.override_glossary, {"entries": [{"ja": "スキル", "zh": "能力"}]})
        engine.update_translation()
        assert engine.rows[0]["key"] != first and engine.rows[1]["key"] == second
    finally:
        engine.cache = cache


def test_failed_metadata_store_is_atomic_and_transient_translation_is_targeted(engine):
    engine.cache.connection.execute("""CREATE TRIGGER fail_metadata BEFORE INSERT ON translation_metadata
        BEGIN SELECT RAISE(ABORT,'metadata failed'); END""")
    key = succeed(engine, "スキルを獲得", "获得技能")
    other = succeed(engine, "普通の文章", "普通句子")
    assert engine.cache.connection.execute("SELECT count(*) FROM translations").fetchone()[0] == 0
    assert engine.cache.lookup("スキルを獲得", key) == ("获得技能", "内存缓存")
    engine.cache.connection.execute("DROP TRIGGER fail_metadata")
    edit(engine, "スキル", "能力")
    assert engine.cache.lookup("スキルを獲得", key) is None
    assert engine.cache.lookup("普通の文章", other) == ("普通句子", "内存缓存")


def test_failed_and_term_warning_never_gain_dependencies(engine):
    accept(engine, "スキルを獲得")
    key, job = engine.jobs.popitem()
    for result, error in ((None, "timeout"), ("错误译名", None)):
        engine.complete_translation(key, job.text, result=result, error=error, context=job.context)
        assert not engine.cache.connection.execute("SELECT * FROM translation_metadata").fetchall()
        assert not engine.cache.connection.execute("SELECT * FROM translation_dependencies").fetchall()
        assert engine.cache.lookup(job.text, key) is None


def test_semantic_numbers_negation_grouping_and_config_stay_separate(engine):
    assert engine._translation_key("スキルが10増えない") != engine._translation_key("スキルが20増えない")
    assert engine._translation_key("スキルが10増えない") != engine._translation_key("スキルが10増える")
    text = "スキルが増えた"
    plain = engine._translation_key(text)
    assert engine._translation_key(text, multiline=True) != plain
    engine.config["translation"]["num_ctx"] += 1
    assert engine._translation_key(text) != plain
    assert collect_dependencies(engine.dictionary_snapshot, "general", text).entries == ()


def wait(predicate, timeout=4):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.005)
    raise AssertionError("worker did not converge")


@pytest.mark.parametrize("change_inflight,late_error", [(False, False), (True, False), (True, True)])
def test_real_worker_preserves_unrelated_inflight_and_dedup(engine, change_inflight, late_error):
    # Hold the first request in flight while the other text remains queued.
    engine.config["translation"]["local_concurrency"] = 1
    started, release = threading.Event(), threading.Event()
    calls = []
    first = "スキルを獲得" if change_inflight else "普通の文章"
    other = "普通の文章" if change_inflight else "スキルを獲得"

    class Translator:
        settings_model = engine.config["translation"]["model"]

        def __init__(self, *args, **kwargs):
            pass

        def translate(self, text):
            calls.append(text)
            if len(calls) == 1:
                started.set()
                assert release.wait(3)
                if late_error:
                    import httpx

                    raise httpx.ConnectError("expired request failed")
                return "获得技能" if change_inflight else "普通句子"
            return "获得能力" if text == "スキルを獲得" else "普通句子"

        def close(self):
            pass

    engine.translator_factory = Translator
    # Initialize just the translation worker via the non-loading list command.
    Translator.list_models = lambda self: []
    engine.model_commands.put("list")
    accept(engine, first, other, first)
    worker = threading.Thread(target=engine._translation_loop, daemon=True)
    engine.threads.append(worker)
    worker.start()
    try:
        assert started.wait(2)
        old_id = next(iter(engine.active_requests))
        edit(engine, "スキル", "能力")
        if not change_inflight:
            assert old_id in engine.inflight_requests.values()
        release.set()
        wait(lambda: all(row["translated"] for row in engine.rows) and not engine.active_requests and not engine.inflight)
        assert calls.count("普通の文章") == 1
        assert calls.count("スキルを獲得") == (2 if change_inflight else 1)
        assert [row["translated"] for row in engine.rows].count("获得能力") == (2 if change_inflight else 1)
        assert not engine.active_requests and not engine.inflight
        assert engine.online
    finally:
        release.set()
        engine.stop.set()
        worker.join(3)


def test_old_page_affected_active_result_cannot_cache_after_dictionary_undo(engine):
    text = "スキルを獲得"
    accept(engine, text)
    key, old = engine.jobs.popitem()
    engine.active_requests[old.request_id] = old
    engine.inflight_requests[key] = old.request_id
    engine.inflight.add(key)
    accept(engine, "別の画面", page_changed=True)
    edit(engine, "スキル", "能力")
    edit(engine, "スキル", "技能", category="基础")
    engine.complete_translation(key, text, result="获得技能", context=old.context,
                                policy_generation=old.policy_generation, request_session=old.session,
                                page_generation=old.page_generation, request_id=old.request_id)
    assert engine.cache.lookup(text, key) is None
    assert engine.rows[0]["text"] == "別の画面" and not engine.rows[0]["translated"]


def test_rename_disable_restore_and_source_only_edits(engine):
    text = "スキルを獲得"
    key = succeed(engine, text, "获得技能")
    data = json.loads(engine.builtin_glossary.read_text(encoding="utf-8"))
    data["entries"][0]["sources"] = [{"review": "更新来源"}]
    write(engine.builtin_glossary, data)
    engine.update_translation()
    assert engine.cache.lookup(text, key)
    engine.edit_dictionary("terms", "save", "スキル", {"ja": "新スキル", "zh": "新技能"}, engine.dictionaries.revision())
    assert engine.cache.lookup(text, key) is None
    renamed = succeed(engine, "新スキルを獲得", "获得新技能")
    engine.edit_dictionary("terms", "delete", "新スキル", None, engine.dictionaries.revision())
    assert engine.cache.lookup("新スキルを獲得", renamed) is None
    plain = succeed(engine, text, "获得能力")
    engine.edit_dictionary("terms", "restore", "スキル", None, engine.dictionaries.revision())
    assert engine.cache.lookup(text, plain) is None


def test_context_from_another_original_cannot_cache_or_display(engine):
    text = "別の原文"
    accept(engine, text)
    key, wrong = engine.rows[0]["key"], engine._translation_context("普通の文章")
    engine.complete_translation(key, text, result="错误对应", context=wrong)
    assert not engine.rows[0]["translated"] and engine.cache.lookup(text, key) is None
    with pytest.raises(ValueError, match="完整依赖"):
        engine.cache.store(key, text, "错误对应", context=wrong)
