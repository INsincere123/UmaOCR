from dataclasses import replace

import pytest

from umaocr.glossary import Term, TranslationPolicy
from umaocr.translation_output import validate_translation


@pytest.mark.parametrize("result", [
    "注意翻译的风格要严格符合《赛马娘 Pretty Derby》游戏本地化风格：自然的中文游戏对白。",
    "参考下面的翻译：\n育成 翻译成 育成\n仅输出译文：默认设置",
    "格式优先：只返回 JSON 对象，translation为本句完整译文。",
    "Your goal is to accurately convey the meaning of the original text.",
    "获得技能。\nスキル 翻译成 技能",
])
def test_explicit_echoes_are_rejected_without_keyword_prompt_requirement(result):
    context = TranslationPolicy("umamusume", (Term("スキル", "技能", "基础"),)).prepare("スキルを獲得した")
    with pytest.raises(ValueError, match="复述了提示指令"):
        validate_translation(result, context)


@pytest.mark.parametrize("model", ["hy-mt2:1.8b-q8_0", "other:latest"])
def test_whole_prompt_and_custom_instruction_echoes_are_rejected(model):
    context = TranslationPolicy("umamusume", model=model).prepare("あ" * 41)
    with pytest.raises(ValueError):
        validate_translation(context.prompt, context)
    custom = replace(TranslationPolicy("general", model=model),
                     prompt_prefix="This long custom instruction must never appear in the translated subtitle.\n").prepare("新しい文章")
    with pytest.raises(ValueError):
        validate_translation(custom.prompt, custom)


@pytest.mark.parametrize("result", ["这个 prompt 是什么意思？", "提示词需要修改吗？", "风格：自然。",
                                    "以下是我们的计划。", "日文译成简体中文", "获得技能。"])
def test_ordinary_words_and_dialogue_are_not_a_keyword_blacklist(result):
    context = TranslationPolicy("umamusume").prepare("このプロンプトはどういう意味？")
    assert validate_translation(result, context) == result


def test_source_literal_instructions_and_unchanged_source_are_allowed():
    policy = TranslationPolicy("general")
    text = "参考下面的翻译：请注意数字。"
    assert validate_translation(text, policy.prepare(text)) == text
    text = "これはとても長い日本語の文章です。そのまま引用してよい。"
    assert validate_translation(text, policy.prepare(text)) == text
