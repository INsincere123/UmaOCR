import json
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from umaocr.cache import TranslationCache
from umaocr.core import TextLine, load_settings
from umaocr.dictionary import affected_reason
from umaocr.engine import Engine
from umaocr.glossary import load_policy


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


@pytest.fixture
def engine(tmp_path):
    write(tmp_path / "config/menu_ja_zh.json", {"entries": {"ホーム": "主页"}})
    write(tmp_path / "config/glossary_ja_zh.json", {"entries": [
        {"ja": "スペシャルウィーク", "zh": "特别周", "category": "角色", "aliases": ["スペ"],
         "sources": [{"review": "测试来源"}]},
        {"ja": "ホーム", "zh": "家", "category": "菜单", "sources": [{"review": "测试来源"}]},
        {"ja": "先行", "zh": "先行", "category": "跑法", "match": "exact", "sources": [{"review": "测试来源"}]},
    ]})
    config = load_settings()
    config["translation"]["mode"] = "umamusume"
    instance = Engine(config, lambda _: None, root=tmp_path)
    instance.online, instance.digest = True, "test-model"
    yield instance
    instance.shutdown()


def edit(engine, kind, action, key=None, entry=None):
    return engine.edit_dictionary(kind, action, key, entry, engine.dictionaries.revision())


def accept(engine, text):
    engine.accept_ocr(engine.session, [TextLine(text, 1, (0, 0, 100, 30))], time.monotonic(), 1)


def test_term_layers_disable_alias_restore_and_legacy_document(engine):
    original = engine.builtin_glossary.read_bytes()
    write(engine.override_glossary, {"entries": [{"ja": "スペシャルウィーク", "zh": "小特", "aliases": ["スペ"]}]})
    engine.update_translation()
    assert engine.policy.exact("スペ") == "小特"
    edit(engine, "terms", "delete", "スペシャルウィーク")
    assert engine.policy.exact("スペ") is None
    assert engine.policy.exact("スペシャルウィーク") is None
    rows = engine.dictionaries.listing("terms")["rows"]
    assert not next(row for row in rows if row["ja"] == "スペシャルウィーク")["enabled"]
    edit(engine, "terms", "restore", "スペシャルウィーク")
    assert engine.policy.exact("スペ") == "特别周"
    assert engine.builtin_glossary.read_bytes() == original
    edit(engine, "terms", "save", entry={"ja": "新語", "zh": "新词"})
    edit(engine, "terms", "delete", "新語")
    assert engine.policy.exact("新語") is None


def test_menu_priority_reload_fallback_and_restart(engine):
    original = (engine.root / "config/menu_ja_zh.json").read_bytes()
    edit(engine, "menu", "save", "ホーム", {"ja": "ホーム", "zh": "主界面"})
    accept(engine, "ホーム")
    assert engine.rows[0]["translated"] == "主界面"
    assert engine.rows[0]["source"] == "菜单词典"
    engine.update_translation("general")
    accept(engine, "ホーム")
    assert engine.rows[0]["translated"] == "主界面"
    second = Engine(engine.config, lambda _: None, root=engine.root)
    try:
        assert second.glossary == second.cache.glossary == engine.glossary
        assert second._lookup("ホーム", "unused") == ("主界面", "菜单词典")
    finally:
        second.shutdown()
    cache, engine.cache = engine.cache, None
    try:
        assert engine._lookup("ホーム", "unused") == ("主界面", "菜单词典")
        with pytest.raises(RuntimeError, match="缓存不可写"):
            edit(engine, "menu", "delete", "ホーム")
    finally:
        engine.cache = cache
    edit(engine, "menu", "delete", "ホーム")
    assert engine._lookup("ホーム", "unused") is None  # General mode has no game terms.
    engine.update_translation("umamusume")
    assert engine._lookup("ホーム", "unused") == ("家", "赛马娘术语")
    edit(engine, "menu", "restore", "ホーム")
    assert engine._lookup("ホーム", "unused") == ("主页", "菜单词典")
    assert (engine.root / "config/menu_ja_zh.json").read_bytes() == original


def test_validation_conflicts_external_edits_and_noop(engine):
    edit(engine, "terms", "save", entry={"ja": "新語", "zh": "新词"})
    revision, session = engine.dictionaries.revision(), engine.session
    assert not edit(engine, "terms", "save", "新語", {"ja": "新語", "zh": "新词"})
    assert (engine.dictionaries.revision(), engine.session) == (revision, session)
    for value, message in (({"ja": "", "zh": "词"}, "ja"),
                           ({"ja": "测试", "zh": ""}, "zh"),
                           ({"ja": "测试", "zh": "冲突", "aliases": ["スペ"]}, "别名冲突")):
        with pytest.raises(ValueError, match=message):
            edit(engine, "terms", "save", entry=value)
    with pytest.raises(ValueError, match="日文重复"):
        edit(engine, "terms", "save", "新語", {"ja": "ホーム", "zh": "词"})
    with engine.override_glossary.open("a", encoding="utf-8") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="刷新"):
        engine.edit_dictionary("terms", "delete", "新語", None, revision)


def test_dictionary_write_and_database_failure_roll_back(engine, monkeypatch):
    from umaocr import dictionary

    policy, snapshot = engine.policy, engine.dictionaries.snapshot()
    original_replace = dictionary.os.replace
    monkeypatch.setattr(dictionary.os, "replace", lambda *_: (_ for _ in ()).throw(OSError("写入失败")))
    with pytest.raises(OSError, match="写入失败"):
        edit(engine, "menu", "save", "ホーム", {"ja": "ホーム", "zh": "首页"})
    assert engine.policy is policy
    assert engine.dictionaries.snapshot() == snapshot
    monkeypatch.setattr(dictionary.os, "replace", original_replace)
    engine.correct("ホーム", "我的主页")
    # Abort an actual transaction after marking a correction, before snapshot commit.
    engine.cache.connection.execute("""CREATE TRIGGER fail_snapshot BEFORE INSERT ON dictionary_state
        BEGIN SELECT RAISE(ABORT,'数据库写入失败'); END""")
    revision = engine.cache.correction("ホーム")["revision"]
    with pytest.raises(sqlite3.IntegrityError, match="数据库写入失败"):
        edit(engine, "menu", "save", "ホーム", {"ja": "ホーム", "zh": "首页"})
    assert engine.cache.correction("ホーム")["revision"] == revision
    assert not engine.cache.correction("ホーム")["needs_review"]
    assert engine.policy is policy
    assert engine.dictionaries.snapshot() == snapshot
    assert not engine.dictionaries.personal["menu"].exists()


def test_legacy_migration_is_idempotent_and_preserves_timestamp(tmp_path):
    menu = tmp_path / "menu.json"
    write(menu, {"entries": {}})
    path = tmp_path / "cache.sqlite3"
    with sqlite3.connect(path) as connection:
        connection.execute("CREATE TABLE corrections(original TEXT PRIMARY KEY,translated TEXT NOT NULL,updated TEXT)")
        connection.execute("INSERT INTO corrections VALUES('原文','旧译','2020-01-01 12:00:00')")
    for _ in range(2):
        cache = TranslationCache(path, menu)
        assert cache.lookup("原文", "none") == ("旧译", "人工修正")
        history = cache.history_page("原文")
        assert len(history) == 1
        assert history[0]["created"] == "2020-01-01 12:00:00"
        assert history[0]["action"] == "历史起始记录"
        cache.close()


def test_history_restore_confirm_revision_and_pagination(engine):
    cache = engine.cache
    engine.correct("原文", "初稿", expected_revision=0)
    first = cache.history_page("原文")[0]
    engine.correct("原文", "定稿", expected_revision=1)
    assert cache.correct("原文", "定稿", expected_revision=2) == 2
    with pytest.raises(ValueError, match="已变化"):
        engine.correct("原文", "过时的修改", expected_revision=1)
    engine.review_correction("原文", 2, first["id"])
    assert cache.correction("原文")["translated"] == "初稿"
    assert len(cache.history_page("原文")) == 3
    assert cache.history_page("原文", limit=1, offset=1)[0]["translated"] == "定稿"
    assert cache.corrections_page("初稿")[0]["original"] == "原文"
    with pytest.raises(ValueError, match="不存在"):
        cache.restore("别的原文", first["id"], 0)


def test_review_uses_both_snapshots_without_prompt_limit_and_preserves_manual(engine):
    text, alias, unrelated = "スペシャルウィークが来た", "スペ", "関係ない文章"
    for value in (text, alias, unrelated, "先行きが不安", "ホーム"):
        engine.correct(value, "人工译文")
    edit(engine, "terms", "save", "スペシャルウィーク", {"ja": "スペシャルウィーク", "zh": "小特"})
    assert engine.cache.correction(text)["needs_review"]
    assert engine.cache.correction(alias)["needs_review"]  # Removed alias matters too.
    assert not engine.cache.correction(unrelated)["needs_review"]
    edit(engine, "terms", "save", "先行", {"ja": "先行", "zh": "前列", "match": "exact"})
    assert not engine.cache.correction("先行きが不安")["needs_review"]
    accept(engine, text)
    assert engine.rows[0]["source"] == "人工修正·待复核"
    assert engine.rows[0]["translated"] == "人工译文"
    assert not engine.jobs
    revision = engine.cache.correction(text)["revision"]
    engine.review_correction(text, revision)
    assert engine.rows[0]["source"] == "人工修正"
    assert engine.cache.history_page(text)[0]["action"] == "确认"
    engine.update_translation("general")
    edit(engine, "terms", "delete", "スペシャルウィーク")
    assert engine.cache.correction(text)["needs_review"]
    edit(engine, "menu", "save", "ホーム", {"ja": "ホーム", "zh": "首页"})
    assert engine.cache.correction("ホーム")["needs_review"]
    edit(engine, "terms", "save", entry={"ja": "関係", "zh": "关系"})
    assert engine.cache.correction(unrelated)["needs_review"]
    old = {"menu": {}, "terms": {}}
    new = {"menu": {}, "terms": {f"語{i}": {"ja": f"語{i}", "zh": "词", "aliases": [], "match": "substring"} for i in range(20)}}
    assert affected_reason(old, new, "語19")


def test_external_change_startup_reconciles_once_and_source_change_does_not_review(engine):
    engine.correct("スペシャルウィークが来た", "特别周来了")
    data = json.loads(engine.builtin_glossary.read_text(encoding="utf-8"))
    data["entries"][0]["sources"] = [{"review": "更新来源说明"}]
    write(engine.builtin_glossary, data)
    engine.update_translation()
    assert not engine.cache.correction("スペシャルウィークが来た")["needs_review"]
    data["entries"][0]["zh"] = "小特"
    write(engine.builtin_glossary, data)
    for _ in range(2):
        second = Engine(engine.config, lambda _: None, root=engine.root)
        try:
            history = second.cache.history_page("スペシャルウィークが来た")
            assert len(history) == 2
            assert history[0]["action"] == "待复核"
        finally:
            second.shutdown()


def test_missing_snapshot_safe_review_cleanup_and_late_result(engine):
    from scripts.clear_translation_cache import clear_database

    engine.correct("原文", "人工译文")
    engine.cache.connection.execute("DELETE FROM dictionary_state")
    engine.cache.connection.commit()
    engine.update_translation()
    assert engine.cache.correction("原文")["needs_review"]
    accept(engine, "スペシャルウィークが来た")
    key, job = engine.jobs.popitem()
    edit(engine, "terms", "delete", "スペシャルウィーク")
    engine.complete_translation(key, job.text, result="旧策略译文", context=job.context, policy_generation=job.policy_generation)
    assert engine.cache.lookup(job.text, key) is None
    accept(engine, "原文")
    engine.complete_translation(engine.rows[0]["key"], "原文", result="迟到自动译文")
    assert engine.rows[0]["translated"] == "人工译文"
    history = engine.cache.history_page("原文")
    clear_database(engine.root / "data/translations.sqlite3")
    assert engine.cache.history_page("原文") == history
    assert engine.cache.correction("原文")["needs_review"]


def test_parallel_stale_correction_only_one_writer_succeeds(engine):
    engine.correct("原文", "初稿", expected_revision=0)

    def save(value):
        try:
            engine.correct("原文", value, expected_revision=1)
            return True
        except ValueError:
            return False

    with ThreadPoolExecutor(2) as executor:
        assert sum(executor.map(save, ["版本一", "版本二"])) == 1
    assert len(engine.cache.history_page("原文")) == 2


def test_disabled_legacy_policy_and_duplicate_keys(engine):
    write(engine.override_glossary, {"entries": [], "disabled": ["スペシャルウィーク"]})
    assert load_policy(builtin=engine.builtin_glossary, overrides=engine.override_glossary).exact("スペ") is None
    write(engine.override_glossary, {"entries": [{"ja": "新語", "zh": "词"}] * 2})
    with pytest.raises(ValueError, match="重复"):
        engine.dictionaries.listing("terms")


def test_broken_terms_general_mode_conservatively_reviews_and_tracks_menu(engine):
    engine.correct("ホーム", "我的主页")
    engine.override_glossary.parent.mkdir(exist_ok=True)
    engine.override_glossary.write_text("broken", encoding="utf-8")
    engine.update_translation("general")
    row = engine.cache.correction("ホーム")
    assert row["needs_review"]
    engine.review_correction("ホーム", row["revision"])
    engine.update_translation()
    assert not engine.cache.correction("ホーム")["needs_review"]
    write(engine.root / "config/menu_ja_zh.json", {"entries": {"ホーム": "首页"}})
    engine.update_translation()
    assert engine.cache.correction("ホーム")["needs_review"]
    with pytest.raises(ValueError):
        edit(engine, "menu", "save", "ホーム", {"ja": "ホーム", "zh": "新主页"})
    assert not engine.dictionaries.personal["menu"].exists()


def test_migration_failure_rolls_back_legacy_schema(tmp_path):
    menu, path = tmp_path / "menu.json", tmp_path / "cache.sqlite3"
    write(menu, {"entries": {}})
    with sqlite3.connect(path) as connection:
        connection.executescript("""
            CREATE TABLE corrections(original TEXT PRIMARY KEY,translated TEXT NOT NULL,updated TEXT);
            INSERT INTO corrections VALUES('原文','旧译','2020-01-01');
            CREATE TABLE correction_history(id INTEGER PRIMARY KEY, original TEXT, before_text TEXT,
                translated TEXT,action TEXT,reason TEXT,created TEXT,revision INTEGER);
            CREATE TRIGGER fail_history BEFORE INSERT ON correction_history
                BEGIN SELECT RAISE(ABORT,'migration failure'); END;
        """)
    with pytest.raises(sqlite3.IntegrityError, match="migration failure"):
        TranslationCache(path, menu)
    with sqlite3.connect(path) as connection:
        assert [row[1] for row in connection.execute("PRAGMA table_info(corrections)")] == ["original", "translated", "updated"]
        assert connection.execute("SELECT translated FROM corrections").fetchone()[0] == "旧译"
        connection.execute("DROP TRIGGER fail_history")
    cache = TranslationCache(path, menu)
    assert len(cache.history_page("原文")) == 1
    cache.close()
