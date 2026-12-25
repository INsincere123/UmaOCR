import json
import shutil
import threading
import time

import httpx
import pytest

from umaocr.core import ROOT, TextLine, fingerprint, load_settings, save_settings
from umaocr.engine import Engine
from umaocr.glossary import Term, TranslationPolicy
from umaocr.model_config import DEFAULT_MODEL, LEGACY_MODEL, options
from umaocr.translation import LlamaAdapter


def wait(predicate):
    deadline = time.monotonic() + 4
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("Model operation did not finish")


@pytest.fixture
def engine(tmp_path):
    (tmp_path / "config").mkdir()
    shutil.copy(ROOT / "config/development.yaml", tmp_path / "config")
    (tmp_path / "config/menu_ja_zh.json").write_text('{"entries":{}}', encoding="utf-8")
    instance = Engine(load_settings(tmp_path), lambda event: None, root=tmp_path)
    yield instance
    instance.shutdown()


def test_local_capacity_defaults_and_saved_override(engine):
    settings = engine.config["translation"]
    assert (settings["local_context_k"], settings["local_concurrency"]) == (16, 8)
    assert settings["api_advanced"]["concurrency"] == 4
    settings["local_concurrency"] = 12
    save_settings(engine.config, engine.root)
    assert load_settings(engine.root)["translation"]["local_concurrency"] == 12


def test_hy_official_input_and_model_options():
    policy = TranslationPolicy("umamusume", (Term("スキル", "技能", "基础"),), model=DEFAULT_MODEL)
    context = policy.prepare("スキルを獲得する")
    assert "スキル 翻译成 技能" in context.prompt
    assert "对白与称呼自然" in context.prompt
    assert "professional" not in context.prompt
    assert "参考下面的翻译" not in policy.prepare("今日は晴れだ").prompt
    general = TranslationPolicy("general", model=DEFAULT_MODEL).prepare("今日は晴れだ")
    assert general.prompt == "译成简体中文，仅输出译文：\n今日は晴れだ"
    assert "风格" not in general.prompt
    assert policy.identity != TranslationPolicy("umamusume", policy.entries, model=LEGACY_MODEL).identity
    settings = load_settings()["translation"]
    assert options(settings)["repeat_penalty"] == 1.05
    assert options({**settings, "model": LEGACY_MODEL})["temperature"] == settings["temperature"]


def test_backend_identity_isolates_old_auto_cache_without_deleting_manual(engine):
    settings = engine.config["translation"]
    previous = fingerprint([engine.policy.base_identity, settings["model"], options(settings),
                            settings.get("source_language", "ja"), settings.get("target_language", "zh-Hans")])
    assert engine._base_translation_id() != previous
    engine.cache.correct("テスト", "人工译文")
    assert engine.cache.lookup("テスト", engine._translation_key("テスト"))[0] == "人工译文"


def test_remove_one_alias_keeps_source_other_alias_and_manual_correction(engine):
    from umaocr.model_import import read_registry, write_registry

    source = engine.root / "中文 模型.gguf"
    source.write_bytes(b"GGUFfixture")
    record = {"source": str(source), "digest": "fixture", "fingerprint": "fixture", "profile": "generic"}
    records = {"umaocr-local-old:latest": record, "gguf:fixture": record}
    write_registry(records, engine.root)
    engine.model_sources = {name: str(source) for name in records}
    engine.select_model("umaocr-local-old:latest")
    engine.cache.correct("テスト", "人工译文")
    worker = threading.Thread(target=engine._translation_loop)
    engine.threads.append(worker)
    worker.start()
    engine.request_model_remove("umaocr-local-old:latest")
    wait(lambda: engine.model_state == "unloaded" and engine.config["translation"]["model"] == DEFAULT_MODEL)
    wait(lambda: "umaocr-local-old:latest" not in engine.model_sources)
    assert list(read_registry(engine.root)) == ["gguf:fixture"]
    assert source.read_bytes() == b"GGUFfixture"
    assert load_settings(engine.root)["translation"]["model"] == DEFAULT_MODEL
    assert engine.cache.lookup("テスト", engine._translation_key("テスト"))[0] == "人工译文"


def test_remove_legacy_record_stays_removed_after_restart(engine):
    from umaocr.model_import import read_registry

    source = engine.root / "model.gguf"
    source.write_bytes(b"GGUFfixture")
    legacy = engine.root / "data/local-models.json"
    legacy.write_text(json.dumps({"old": {"source": str(source), "profile": "generic"}}), encoding="utf-8")
    original = legacy.read_bytes()
    engine.model_sources["old"] = str(source)
    engine._remove_local_model("old")
    assert read_registry(engine.root) == {}
    assert legacy.read_bytes() == original and source.exists()


def test_remove_failure_restores_registry_and_keeps_selection(engine, monkeypatch):
    from umaocr import engine as engine_module
    from umaocr.model_import import read_registry, write_registry

    records = {"external": {"source": "missing.gguf", "profile": "generic"}}
    write_registry(records, engine.root)
    engine.model_sources["external"] = "missing.gguf"
    engine.select_model("external")

    def denied(*args):
        raise OSError("cannot save settings")

    monkeypatch.setattr(engine_module, "save_settings", denied)
    with pytest.raises(OSError, match="settings"):
        engine._remove_local_model("external")
    assert read_registry(engine.root) == records
    assert engine.config["translation"]["model"] == "external"


def test_remove_requires_release_for_other_model_and_builtin_can_clear(engine):
    engine.request_model_remove(DEFAULT_MODEL)
    assert engine.model_state == "removing"
    engine.model_state = "loaded"
    with pytest.raises(ValueError, match="卸载"):
        engine.request_model_remove("external")


def test_idle_worker_never_constructs_translator_and_exit_leaves_service(engine, monkeypatch):
    engine.translator_factory = lambda *args, **kwargs: pytest.fail("Implicit model initialization")
    worker = threading.Thread(target=engine._translation_loop)
    engine.threads.append(worker)
    worker.start()
    engine.accept_ocr(0, [TextLine("新しい文章", 0.99, (0, 0, 100, 30))], time.monotonic(), 1)
    time.sleep(0.1)
    assert not engine.online and not engine.connecting and not engine.jobs
    assert engine.rows[0]["phase"] == "等待加载模型"
    engine.shutdown(stop_service=True)
    assert not worker.is_alive()


@pytest.mark.parametrize("network_error", [False, True])
def test_unload_discards_blocked_result_and_model_switch_keeps_corrections(engine, network_error):
    started, release = threading.Event(), threading.Event()
    calls = []

    class Translator:
        def __init__(self, settings, timeout):
            self.model = settings["model"]

        def connect(self):
            calls.append(("load", self.model))
            return "digest-" + self.model

        def translate(self, text):
            started.set()
            assert release.wait(3)
            if network_error:
                raise httpx.ConnectError("late disconnect")
            return "迟到的结果"

        def unload(self):
            calls.append(("unload", self.model))

        def close(self):
            pass

    engine.translator_factory = Translator
    worker = threading.Thread(target=engine._translation_loop)
    engine.threads.append(worker)
    worker.start()
    engine.request_model("load")
    wait(lambda: engine.online)
    with pytest.raises(ValueError, match="卸载"):
        engine.select_model(LEGACY_MODEL)
    engine.accept_ocr(0, [TextLine("新しい文章", 0.99, (0, 0, 100, 30))], time.monotonic(), 1)
    assert started.wait(2)
    key = engine.rows[0]["key"]
    engine.request_model("unload")
    assert not engine.online and engine.model_state == "unloading"
    release.set()
    wait(lambda: engine.model_state == "unloaded")
    assert engine.rows[0]["translated"] == ""
    assert engine.cache.lookup("新しい文章", key) is None
    engine.cache.correct("新しい文章", "人工修正")
    engine.select_model(LEGACY_MODEL)
    assert engine.rows[0]["key"] != key
    assert engine.rows[0]["translated"] == "人工修正"
    save_settings(engine.config, engine.root)
    assert load_settings(engine.root)["translation"]["model"] == LEGACY_MODEL
    assert calls == [("load", DEFAULT_MODEL), ("unload", DEFAULT_MODEL)]


def test_adapter_list_and_unload_never_contact_external_services(tmp_path):
    adapter = LlamaAdapter({**load_settings()["translation"], "root": tmp_path}, transport=httpx.MockTransport(lambda request: pytest.fail("unexpected HTTP")))
    assert adapter.list_models()[0]["name"] == DEFAULT_MODEL
    adapter.unload()
    adapter.close()


def test_load_failure_retry_and_unload_failure_locks_selection(engine):
    attempts = []

    class Translator:
        def __init__(self, settings, timeout):
            pass

        def connect(self):
            attempts.append(1)
            if len(attempts) == 1:
                raise RuntimeError("missing model")
            return "digest"

        def unload(self):
            raise RuntimeError("busy")

        def close(self):
            pass

    engine.translator_factory = Translator
    worker = threading.Thread(target=engine._translation_loop)
    engine.threads.append(worker)
    worker.start()
    engine.request_model("load")
    wait(lambda: engine.model_state == "failed")
    engine.request_model("load")
    wait(lambda: engine.model_state == "loaded")
    engine.request_model("unload")
    wait(lambda: engine.model_state == "unload_failed")
    with pytest.raises(ValueError):
        engine.select_model(LEGACY_MODEL)


def test_adapter_constructor_failure_does_not_kill_worker(engine):
    def broken(settings, timeout):
        raise ValueError("bad transport configuration")

    engine.translator_factory = broken
    worker = threading.Thread(target=engine._translation_loop)
    engine.threads.append(worker)
    worker.start()
    engine.request_model("load")
    wait(lambda: engine.model_state == "failed")
    assert worker.is_alive() and not engine.online


def test_hy_source_constraints_preserve_source_and_limit_prompt():
    from dataclasses import replace

    from umaocr.glossary import source_constraints

    terms = (Term("ミホノブルボン", "美浦波旁", "角色"),)
    policy = TranslationPolicy("umamusume", terms, model=DEFAULT_MODEL)
    text = "ミホノブルボンとトレーニングをする。残り２５０ｍ以下で、体力30以上なら、スピードは7上がらない。"
    context = policy.prepare(text)
    hints = dict(context.semantic_hints)
    assert hints["残り２５０ｍ以下"] == "剩余距离小于或等于250米"
    assert hints["30以上"] == "大于或等于30"
    assert hints["7上がらない"] == "不会提高7"
    assert hints["ミホノブルボンとトレーニング"] == "和美浦波旁一起训练"
    assert context.text == text and context.prompt.endswith(text)
    assert context.terms == terms
    assert not context.missing_terms("与美浦波旁一同训练")  # Do not require literal grammatical hints.
    assert not TranslationPolicy("general", terms, model=DEFAULT_MODEL).prepare(text).semantic_hints
    assert dict(replace(policy, model=LEGACY_MODEL).prepare(text).semantic_hints) == dict(hints)
    assert source_constraints("体力30未満", ()) == (("30未満", "小于30"),)
    assert not source_constraints("普通の会話", ())
    assert dict(source_constraints("-20以下、＋５以上、2.5%未満", ())) == {"-20以下": "小于或等于-20", "＋５以上": "大于或等于+5", "2.5%未満": "小于2.5%"}
    assert not source_constraints("1,200以下", ())  # Unsupported grouping must not match a partial number.
    assert not source_constraints("ミホノブルボンとトレーニングを比較する", terms)
    assert dict(source_constraints("ミホノブルボンとお出かけする", terms))["ミホノブルボンとお出かけ"] == "和美浦波旁一起外出"
    bounded = source_constraints("、".join(f"{number}以下" for number in range(100)), ())
    assert len(bounded) == 8 and sum(len(ja) + len(zh) + len(" 翻译成 \n") for ja, zh in bounded) <= 256


def test_hy_prompt_rule_revision_changes_base_identity(monkeypatch):
    from umaocr import glossary

    original = TranslationPolicy("umamusume", model=DEFAULT_MODEL).base_identity
    general = TranslationPolicy("general", model=DEFAULT_MODEL).identity
    legacy = TranslationPolicy("umamusume", model=LEGACY_MODEL).identity
    monkeypatch.setattr(glossary, "HY_CONSTRAINT_VERSION", "future-rule-revision")
    assert TranslationPolicy("umamusume", model=DEFAULT_MODEL).base_identity != original
    assert TranslationPolicy("general", model=DEFAULT_MODEL).identity == general
    assert TranslationPolicy("umamusume", model=LEGACY_MODEL).identity != legacy


def test_quality_terms_respect_personal_overrides_and_disabled(tmp_path):
    from umaocr.glossary import load_policy

    override = tmp_path / "personal.json"
    override.write_text(json.dumps({"entries": [{"ja": "適性", "zh": "适应力"}], "disabled": ["絶好調"]}), encoding="utf-8")
    policy = load_policy(model=DEFAULT_MODEL, overrides=override)
    context = policy.prepare("差しの適性が上がり、やる気が絶好調になる。")
    assert "適性 翻译成 适应力" in context.prompt
    assert "絶好調 翻译成" not in context.prompt
    assert not context.semantic_hints  # No hidden built-in lexical hint bypasses the override.


def test_glossary_rebuild_retains_reviewed_quality_terms():
    from scripts.build_glossary import build

    class OfflineApi:
        metrics = {}

        def get(self, params):
            assert params["action"] == "parse"
            return {"parse": {"links": []}}

    glossary, _ = build(None, api=OfflineApi())
    entries = {entry["ja"]: entry for entry in glossary["entries"]}
    assert entries["適性"]["zh"] == "适应性" and entries["適性"]["match"] == "substring"
    assert entries["絶好調"]["zh"] == "绝佳" and entries["絶好調"]["match"] == "substring"
    assert entries["普通"]["match"] == "exact"
