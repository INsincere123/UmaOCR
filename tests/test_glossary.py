import json
import time
from dataclasses import FrozenInstanceError, replace

import httpx
import pytest

from umaocr.core import ROOT, TextLine, load_settings, save_settings
from umaocr.engine import Engine
from umaocr.glossary import (
    OFFICIAL_PREFIX,
    Term,
    TranslationPolicy,
    load_policy,
    parse_entries,
)
from umaocr.translation import LlamaAdapter


@pytest.mark.parametrize("model", ["hy-mt2:1.8b-q8_0", "other:latest"])
@pytest.mark.parametrize("text,task", [
    ("ありがとう！", "short"), (" ありがとう！\n", "short"), ("あ" * 40, "short"),
    ("あ" * 41, "game"), ("また走ろう。\n一緒にね！", "game"), ("", "game"),
    ("残り200m以下", "game"), ("体力が10上がらない", "game"),
])
def test_task_templates_preserve_short_boundaries_and_semantic_constraints(model, text, task):
    from umaocr.model_config import HY_PREFIX, HY_STYLE

    context = TranslationPolicy("umamusume", model=model).prepare(text)
    assert context.task == task and context.prompt.endswith(text)
    assert not context.terms and "Terminology:" not in context.prompt and "参考下面的翻译" not in context.prompt
    if task == "short":
        assert context.prompt == (HY_PREFIX if model.startswith("hy-mt2:") else OFFICIAL_PREFIX) + text
        assert HY_STYLE not in context.prompt
    if "以下" in text or "上がらない" in text:
        assert context.semantic_hints
        assert all(source in text and target in context.prompt for source, target in context.semantic_hints)


@pytest.mark.parametrize("model", ["hy-mt2:1.8b-q8_0", "other:latest"])
@pytest.mark.parametrize("custom", [{"prompt_prefix": ""}, {"game_style": ""},
                                    {"prompt_prefix": "自定义前缀：\n", "game_style": "用户风格"}])
def test_custom_templates_never_take_shortcut(model, custom):
    policy = TranslationPolicy("umamusume", model=model, **custom)
    context = policy.prepare("ありがとう！")
    assert context.task == "game"
    for value in custom.values():
        assert value in context.prompt


def test_prompt_version_isolates_automatic_cache_and_rejects_old_context(engine, monkeypatch):
    import umaocr.glossary as module

    text = "ありがとう！"
    old_context = engine._translation_context(text)
    old_key = engine._translation_key(text, context=old_context)
    engine.cache.store(old_key, text, "旧自动译文", context=old_context)
    engine.cache.correct("別の文章", "人工修正")
    general = TranslationPolicy("general").identity
    monkeypatch.setattr(module, "PROMPT_TASK_VERSION", "test-next-prompt-version")
    engine.policy = replace(engine.policy)
    current = engine._translation_context(text)
    new_key = engine._translation_key(text, context=current)
    assert old_key != new_key and old_context.base_policy_id != current.base_policy_id
    assert engine.cache.lookup(text, new_key) is None
    assert engine.cache.lookup(text, old_key)[0] == "旧自动译文"
    assert engine.cache.lookup("別の文章", new_key)[0] == "人工修正"
    assert not engine._context_current(text, old_context)
    assert engine._context_current(text, current)
    assert TranslationPolicy("general").identity == general
    generic = TranslationPolicy("umamusume", model="other:latest").identity
    monkeypatch.setattr(module, "HY_CONSTRAINT_VERSION", "test-next-source-constraints")
    assert TranslationPolicy("umamusume", model="other:latest").identity != generic
    assert TranslationPolicy("general").identity == general


@pytest.mark.parametrize("echo", ["current", "legacy"])
def test_instruction_echo_cannot_be_displayed_or_written_as_success(engine, echo):
    text = "変更"
    accept(engine, text)
    row = engine.rows[0]
    context = engine._row_context(row)
    bad = context.prompt if echo == "current" else "注意翻译的风格要严格符合《赛马娘 Pretty Derby》游戏本地化风格：自然的中文游戏对白。"
    engine.complete_translation(row["key"], text, result=bad, context=context)
    assert not row["translated"] and row["source"] == "失败"
    assert "复述了提示指令" in row["error"]
    assert engine.cache.lookup(text, row["key"]) is None
    assert row["key"] not in engine.cache.memory
    # Explicit human corrections retain their priority, including literal text.
    engine.correct(text, bad)
    assert engine.cache.lookup(text, row["key"])[0] == bad


@pytest.mark.parametrize("mode", ["general", "umamusume"])
def test_output_validator_version_also_isolates_custom_template_cache(engine, monkeypatch, mode):
    import umaocr.glossary as module

    engine.policy = TranslationPolicy(mode, prompt_prefix="", game_style="")
    text = "変更"
    old = engine._translation_context(text)
    key = engine._translation_key(text, context=old)
    engine.cache.store(key, text, "旧版自动结果", context=old)
    monkeypatch.setattr(module, "OUTPUT_VERSION", "test-next-output-validation")
    engine.policy = replace(engine.policy)
    current = engine._translation_context(text)
    assert current.prompt == old.prompt
    assert engine._translation_key(text, context=current) != key
    assert not engine._context_current(text, old)


def entry(ja="スペシャルウィーク", zh="特别周", **extra):
    return {
        "ja": ja,
        "zh": zh,
        "category": "角色",
        "sources": [{"url": "https://wiki.biligame.com/umamusume/特别周"}],
        **extra,
    }


def test_imported_snapshot_has_verified_sources_and_no_variant_duplicates():
    data = json.loads((ROOT / "config/glossary_ja_zh.json").read_text(encoding="utf-8"))
    policy = load_policy(overrides=ROOT / "reports/nonexistent-overrides.json")
    roles = [item for item in data["entries"] if item["category"] == "角色"]
    assert len(roles) == data["provenance"]["verified_characters"]
    assert len({item["role_id"] for item in roles}) == len(roles)
    assert all(
        source["revision"] and source["timestamp"]
        for item in roles
        for source in item["sources"]
    )
    assert policy.exact("スペシャルウィーク") == "特别周"
    assert policy.exact("トウカイテイオー") == "东海帝皇"


@pytest.mark.parametrize(
    "data",
    [
        {},
        {"entries": {}},
        {"entries": [entry(ja="")]},
        {"entries": [entry(zh="bad\ntext")]},
        {"entries": [entry(sources=[])]},
        {"entries": [entry(sources=[{"url": None}])]},
        {"entries": [entry(sources=[{"review": []}])]},
        {"entries": [entry(), entry(zh="其他名字")]},
        {"entries": [entry(aliases="スペ")]},
    ],
)
def test_invalid_dictionary_is_rejected(data):
    with pytest.raises(ValueError):
        parse_entries(data)


def test_personal_overrides_and_exact_only_nicknames(tmp_path):
    builtin, personal = tmp_path / "builtin.json", tmp_path / "personal.json"
    builtin.write_text(json.dumps({"entries": [entry()]}), encoding="utf-8")
    personal.write_text(
        json.dumps(
            {
                "entries": [
                    {"ja": "スペシャルウィーク", "zh": "小特", "aliases": ["スペ"]}
                ]
            }
        ),
        encoding="utf-8",
    )
    policy = load_policy(builtin=builtin, overrides=personal)
    assert policy.exact("スペシャルウィーク") == "小特"
    assert policy.exact("スペ") == "小特"
    assert not policy.prepare("スペースが空いている").terms
    assert policy.prepare("スペシャルウィークが来た").terms[0].zh == "小特"
    with pytest.raises(ValueError, match="别名冲突"):
        TranslationPolicy(
            "umamusume",
            (Term("特別", "A", "角色", ("別名",)), Term("別名", "B", "角色")),
        )


def test_longest_matching_prompt_bounds_and_immutable_context():
    policy = TranslationPolicy(
        "umamusume",
        (Term("スキル", "技能", "基础"), Term("スキルPt", "技能点", "基础")),
    )
    context = policy.prepare("スキルPtが10増えた")
    assert [term.ja for term in context.terms] == ["スキルPt"]
    assert context.prompt.endswith(context.text)
    with pytest.raises(FrozenInstanceError):
        context.prompt = "changed"
    terms = tuple(
        Term(f"固有用語{index:02}", "目标" * 15 + str(index), "测试")
        for index in range(20)
    )
    context = TranslationPolicy("umamusume", terms).prepare(
        "、".join(term.ja for term in terms)
    )
    assert 0 < len(context.terms) <= 8
    assert sum(len(term.mapping()) for term in context.terms) <= 256


def test_general_prompt_and_policy_hash_track_effective_content():
    plain = TranslationPolicy("general", model="other:latest")
    game = TranslationPolicy("umamusume", (Term("スキル", "技能", "基础"),), model="other:latest")
    assert plain.prepare("Start").prompt == "Translate to Simplified Chinese. Translation only.\nSource:\nStart"
    assert replace(plain, prompt_prefix="Custom: ").prepare("Start").prompt == "Custom: Start"
    assert plain.exact("スキル") is None
    assert plain.identity != game.identity
    assert game.identity != replace(game, style="Another style").identity
    assert (
        game.identity
        != replace(game, entries=(Term("スキル", "能力", "基础"),)).identity
    )


def test_ambiguous_short_terms_do_not_constrain_ordinary_dialogue():
    policy = load_policy(overrides=ROOT / "reports/nonexistent-overrides.json")
    assert not policy.prepare("芝居の先行きはどうなるの？今日は普通に話そう").terms
    assert policy.exact("芝") == "草地"
    assert policy.exact("先行") == "先行"
    assert policy.exact("絶好調") == "绝佳"


@pytest.fixture
def engine(tmp_path):
    (tmp_path / "config").mkdir()
    (tmp_path / "config/menu_ja_zh.json").write_text(
        '{"entries":{"ホーム":"主页"}}', encoding="utf-8"
    )
    (tmp_path / "config/glossary_ja_zh.json").write_text(
        json.dumps({"entries": [entry(), entry(ja="ホーム", zh="自定义主界面")]}),
        encoding="utf-8",
    )
    config = load_settings()
    config["translation"]["mode"] = "umamusume"
    instance = Engine(config, lambda event: None, root=tmp_path)
    instance.online = True
    yield instance
    instance.shutdown()


def accept(engine, text):
    engine.accept_ocr(
        engine.session, [TextLine(text, 0.99, (0, 0, 100, 30))], time.monotonic(), 1
    )


def test_exact_terms_no_model_and_manual_menu_priority(engine):
    accept(engine, "スペシャルウィーク")
    assert engine.rows[0]["translated"] == "特别周" and not engine.jobs
    assert engine.rows[0]["source"] == "赛马娘术语"
    engine.correct("スペシャルウィーク", "我的译名")
    engine.update_translation("general")
    accept(engine, "スペシャルウィーク")
    assert engine.rows[0]["translated"] == "我的译名"
    engine.update_translation("umamusume")
    accept(engine, "ホーム")
    assert engine.rows[0]["translated"] == "主页" and not engine.jobs


def test_candidate_warning_not_cached_or_automatically_retried(engine):
    text = "スペシャルウィークが来た"
    accept(engine, text)
    key, job = engine.jobs.popitem()
    engine.complete_translation(
        key,
        text,
        result="特殊的一周来了",
        context=job.context,
        policy_generation=job.policy_generation,
    )
    assert engine.rows[0]["translated"] == "特殊的一周来了"
    assert engine.rows[0]["source"] == "术语待核对"
    assert engine.cache.lookup(text, key) is None
    assert not engine.all_reported
    accept(engine, text)
    assert not engine.jobs
    engine.correct(text, "特别周来了")
    assert engine.rows[0]["source"] == "人工修正"


def test_switch_reload_cycle_rejects_late_results_and_old_keys(engine):
    text = "スペシャルウィークが来た"
    accept(engine, text)
    old_key, old_job = engine.jobs.popitem()
    engine.inflight.add(old_key)
    engine.update_translation("general")
    accept(engine, text)
    assert engine.rows[0]["key"] != old_key
    engine.update_translation("umamusume")
    accept(engine, text)
    assert old_key in engine.jobs
    engine.complete_translation(
        old_key,
        text,
        result="特别周来了",
        context=old_job.context,
        policy_generation=old_job.policy_generation,
    )
    assert not engine.rows[0]["translated"]
    assert engine.cache.lookup(text, old_key) is None
    before = engine.policy
    engine.builtin_glossary.write_text("broken", encoding="utf-8")
    with pytest.raises(ValueError):
        engine.update_translation()
    assert engine.policy is before


def test_startup_invalid_override_blocks_model_but_keeps_menu(engine):
    engine.override_glossary.write_text("invalid", encoding="utf-8")
    second = Engine(engine.config, lambda event: None, root=engine.root)
    second.online = True
    try:
        accept(second, "普通の文章")
        assert not second.jobs and "术语表不可用" in second.rows[0]["error"]
        accept(second, "ホーム")
        assert second.rows[0]["translated"] == "主页"
        second.update_translation("general")
        accept(second, "普通の文章")
        assert len(second.jobs) == 1
    finally:
        second.shutdown()


def test_adapter_sends_bound_snapshot_in_single_request():
    policy = TranslationPolicy("umamusume", (Term("スキル", "技能", "基础"),))
    context = policy.prepare("スキルを獲得する")
    calls = []

    def request(request):
        payload = json.loads(request.content)
        calls.append(payload)
        assert payload["messages"] == [{"role": "user", "content": context.prompt}]
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "获得技能"}, "finish_reason": "stop"}]}
        )

    adapter = LlamaAdapter(
        load_settings()["translation"], transport=httpx.MockTransport(request)
    )
    assert adapter.translate(context.text, context=context) == "获得技能"
    assert len(calls) == 1
    with pytest.raises(ValueError, match="不一致"):
        adapter.translate("different", context=context)
    adapter.close()


def test_mode_setting_persists(engine):
    import shutil

    shutil.copyfile(
        ROOT / "config/development.yaml", engine.root / "config/development.yaml"
    )
    engine.config["region"] = None
    engine.config["ignored_regions"] = []
    engine.update_translation("general")
    save_settings(engine.config, engine.root)
    assert load_settings(engine.root)["translation"]["mode"] == "general"


def test_reload_override_changes_automatic_cache_but_keeps_corrections(engine):
    text = "スペシャルウィークが来た"
    accept(engine, text)
    key = engine.rows[0]["key"]
    engine.cache.store(key, text, "特别周来了", context=engine._translation_context(text))
    engine.correct("別の文章", "我的人工修正")
    engine.override_glossary.write_text(
        json.dumps({"entries": [{"ja": "スペシャルウィーク", "zh": "小特"}]}),
        encoding="utf-8",
    )
    engine.update_translation()
    accept(engine, text)
    assert engine.rows[0]["key"] != key
    assert not engine.rows[0]["translated"]
    assert engine.cache.lookup(text, key) is None
    accept(engine, "別の文章")
    assert engine.rows[0]["translated"] == "我的人工修正"


def test_importer_only_accepts_explicit_fields_dedupes_and_reports_conflicts(
    monkeypatch,
):
    import runpy

    importer = runpy.run_path(str(ROOT / "scripts/build_glossary.py"))
    monkeypatch.setattr(time, "sleep", lambda seconds: None)
    assert importer["field"]("|日文名={{unknown}}", "日文名") is None
    assert importer["field"]("|日文名=名前 <!-- verified -->", "日文名") == "名前"
    contents = [
        "|角色ID=1001\n|日文名=スペシャルウィーク\n|中文名=特别周",
        "|角色ID=1001\n|日文名=スペシャルウィーク\n|中文名=特别周",
        "|角色ID=1002\n|日文名=サイレンススズカ\n|中文名=无声铃鹿",
        "|角色ID=1002\n|日文名=サイレンススズカ\n|中文名=冲突译名",
        "|角色ID=1003\n|日文名=名前\n|昵称=衣装名",
    ]
    requests = []

    def response(request):
        requests.append(request)
        if request.url.params["action"] == "parse":
            return httpx.Response(
                200,
                json={
                    "parse": {
                        "links": [{"ns": 0, "*": f"角色{index}"} for index in range(5)]
                        + [{"ns": 0, "*": "简中赛马娘一览"}]
                    }
                },
            )
        return httpx.Response(
            200,
            json={
                "query": {
                    "pages": [
                        {
                            "title": f"角色{index}",
                            "revisions": [
                                {
                                    "revid": index + 1,
                                    "timestamp": "2026-10-15T00:00:00Z",
                                    "slots": {"main": {"content": content}},
                                }
                            ],
                        }
                        for index, content in enumerate(contents)
                    ]
                }
            },
        )

    with httpx.Client(transport=httpx.MockTransport(response)) as client:
        glossary, report = importer["build"](client)
    assert len(requests) == 2
    assert report["listed_pages"] == 5
    assert report["verified_characters"] == 1
    assert len(report["skipped"]) == len(report["conflicts"]) == 1
    roles = [item for item in glossary["entries"] if item["category"] == "角色"]
    assert len(roles) == 1 and len(roles[0]["sources"]) == 2
    assert roles[0]["aliases"] == []
    assert parse_entries(glossary)["スペシャルウィーク"].zh == "特别周"
