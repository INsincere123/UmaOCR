"""Reject clear instruction echoes without rewriting or guessing a translation."""

import re
import unicodedata

OUTPUT_VERSION = "translation-output-v1"
ERROR = "翻译结果复述了提示指令，未显示或保存；请重译本句"
ECHO_MARKERS = (
    "注意翻译的风格要严格符合", "参考下面的翻译：", "当前待译句及其翻译要求：",
    "本句的语义约束（不是待译原文）", "格式优先：只返回 JSON", "以下是当前句翻译任务：",
    "Your goal is to accurately convey", "Produce only the Chinese (Simplified) translation",
    "译成简体中文，仅输出译文：",
)


def compact(value):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", value)).casefold()


def validate_translation(result, context):
    """Context is duck-typed to avoid coupling the policy and result validator.

    Matching the word 'prompt' or an ordinary translated phrase is insufficient.
    Only explicit instruction fragments absent from the source are rejected.
    """
    if not isinstance(result, str) or not result.strip():
        raise ValueError("翻译返回空白，未保存译文")
    output, source = compact(result), compact(context.text)
    prompt = compact(context.prompt)
    if len(prompt) - len(source) >= 8 and prompt in output and prompt not in source:
        raise ValueError(ERROR)
    if re.search(r"</?(?:think|analysis)>", result, re.I):
        raise ValueError("翻译返回思考内容，未保存译文")
    for marker in ECHO_MARKERS:
        value = compact(marker)
        if value in output and value not in source:
            raise ValueError(ERROR)
    # Full/partial verbatim instructions from built-in or custom templates.
    # Never compare source/history lines or a short term target on its own.
    references = tuple(getattr(context, "dependency_sources", ()))
    for line in context.prompt.splitlines():
        value = compact(line)
        if (len(value) >= 18 and value not in source
                and not any(compact(reference) in value for reference in references if reference)
                and value in output):
            raise ValueError(ERROR)
    for term in context.terms:
        for mapping in (term.mapping(), f"{term.ja} 翻译成 {term.zh}"):
            value = compact(mapping)
            if value in output and value not in source:
                raise ValueError(ERROR)
    return result
