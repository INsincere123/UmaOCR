"""Immutable offline translation policies shared by matching, prompts and caching."""

import json
import re
import unicodedata
from dataclasses import dataclass, field, replace
from functools import cached_property
from pathlib import Path

from .core import ROOT, fingerprint, normalize
from .dependencies import DictionaryDependencies
from .model_config import (
    DEFAULT_MODEL,
    HY_CONSTRAINT_VERSION,
    HY_PREFIX,
    HY_STYLE,
    PROMPT_TASK_VERSION,
    is_hy,
)
from .performance import measure_stage
from .translation_output import OUTPUT_VERSION

OFFICIAL_PREFIX = "Translate Japanese to Simplified Chinese. Translation only.\nSource:\n"
GENERAL_HY_PREFIX = "译成简体中文，仅输出译文：\n"
GENERAL_PREFIX = "Translate to Simplified Chinese. Translation only.\nSource:\n"
GAME_STYLE = HY_STYLE + "\n"
MODES = ("umamusume", "general")


@dataclass(frozen=True)
class Term:
    ja: str
    zh: str
    category: str
    aliases: tuple[str, ...] = ()
    match: str = "substring"

    def mapping(self):
        return f"{self.ja} => {self.zh}\n"


@dataclass(frozen=True)
class TranslationContext:
    text: str
    policy_id: str
    prompt: str
    terms: tuple[Term, ...]
    dependencies: DictionaryDependencies | None = None
    base_policy_id: str = ""
    request_revision: int = 0
    cache_epoch: int = 0
    semantic_hints: tuple[tuple[str, str], ...] = ()
    task: str = "general"
    diagnostic_timings: tuple[tuple[str, float], ...] = field(default=(), compare=False, repr=False)

    def missing_terms(self, translated):
        return tuple(term for term in self.terms if term.zh not in translated)


def source_constraints(text, terms):
    """Bounded grammatical hints, not replacement translations or extra model calls.

    Only visible source spans are used. These hints are deliberately absent from
    missing_terms: equivalent Chinese wording is allowed. No source is rewritten.
    """
    candidates = []
    for match in re.finditer(r"(?<![0-9０-９.,，．+＋−-])(?:残り)?[+＋−-]?[0-9０-９]+(?:[.．][0-9０-９]+)?(?:[%％mｍ秒回]|メートル)?(?:以上|以下|未満)", text):
        source = match.group()
        normalized = unicodedata.normalize("NFKC", source)
        parsed = re.fullmatch(r"(残り)?([+−-]?\d+(?:\.\d+)?)(%|m|秒|回|メートル)?(以上|以下|未満)", normalized)
        remaining, number, unit, comparison = parsed.groups()
        unit = {"m": "米", "メートル": "米"}.get(unit, unit or "")
        prefix = "剩余距离" if remaining and unit == "米" else "剩余" if remaining else ""
        operator = {"以上": "大于或等于", "以下": "小于或等于", "未満": "小于"}[comparison]
        candidates.append((source, prefix + operator + number + unit))
    for match in re.finditer(r"(?<![0-9０-９.,，．+＋−-])([+＋−-]?[0-9０-９]+(?:[.．][0-9０-９]+)?)上がらない", text):
        candidates.append((match.group(), "不会提高" + unicodedata.normalize("NFKC", match[1])))
    for term in terms:
        for action, translated in (("トレーニング", "训练"), ("お出かけ", "外出")):
            source = term.ja + "と" + action
            if re.search(re.escape(source) + r"(?:を)?(?:する|し|に)", text):
                candidates.append((source, "和" + term.zh + "一起" + translated))
    for source, target in (("べ、別に", "才、才不是"),):
        if source in text:
            candidates.append((source, target))
    selected, length = [], 0
    for pair in dict.fromkeys(candidates):
        size = len(pair[0]) + len(pair[1]) + len(" 翻译成 \n")
        if len(selected) < 8 and length + size <= 256:
            selected.append(pair)
            length += size
    return tuple(selected)


def prompt_task(text, *, mode, terms=(), hints=(), custom=False):
    """Classify frozen request inputs without an extra inference or UI state."""
    if mode == "general":
        return "general"
    stripped = text.strip()
    if (not custom and 0 < len(stripped) <= 40 and len(stripped.splitlines()) == 1
            and not terms and not hints):
        return "short"
    return "game"


def _string(value, field):
    if (
        not isinstance(value, str)
        or not value.strip()
        or len(value) > 128
        or any(ord(character) < 32 for character in value)
    ):
        raise ValueError(f"术语 {field} 须为不超过 128 字符的非空单行文本")
    return normalize(value)


def parse_entries(data, *, personal=False):
    if not isinstance(data, dict) or not isinstance(data.get("entries"), list):
        raise ValueError("术语表须包含 entries 列表")
    entries = {}
    for item in data["entries"]:
        if not isinstance(item, dict):
            raise ValueError("术语词条须为对象")
        ja, zh = _string(item.get("ja"), "ja"), _string(item.get("zh"), "zh")
        category = _string(
            item.get("category", "个人术语" if personal else None), "category"
        )
        aliases = item.get("aliases", [])
        if not isinstance(aliases, list):
            raise ValueError("术语 aliases 须为列表")
        aliases = tuple(dict.fromkeys(_string(alias, "alias") for alias in aliases))
        sources = item.get("sources", [{"review": "个人设置"}] if personal else [])
        if (
            not isinstance(sources, list)
            or not sources
            or not all(
                isinstance(source, dict)
                and (
                    (
                        isinstance(source.get("url"), str)
                        and source["url"].startswith("https://")
                    )
                    or (
                        isinstance(source.get("review"), str)
                        and source["review"].strip()
                    )
                )
                for source in sources
            )
        ):
            raise ValueError(f"术语缺少有效来源：{ja}")
        match = item.get("match", "substring")
        if match not in ("substring", "exact"):
            raise ValueError(f"术语匹配模式无效：{ja}")
        entry = Term(ja, zh, category, aliases, match)
        if ja in entries:
            raise ValueError(f"同一日文存在重复词条或冲突配置：{ja}")
        entries[ja] = entry
    return entries


@dataclass(frozen=True)
class TranslationPolicy:
    mode: str = "general"
    entries: tuple[Term, ...] = ()
    style: str = GAME_STYLE
    model: str = DEFAULT_MODEL
    profile: str = "auto"
    prompt_prefix: str | None = None
    game_style: str | None = None
    index: object = field(default=None, compare=False, repr=False)

    def __post_init__(self):
        if self.index is not None and self.index.entries != self.entries:
            object.__setattr__(self, "index", None)
        if self.mode not in MODES:
            raise ValueError(f"未知翻译模式：{self.mode}")
        targets = {entry.ja: entry.zh for entry in self.entries}
        for entry in self.entries:
            for alias in entry.aliases:
                if alias in targets and targets[alias] != entry.zh:
                    raise ValueError(f"术语别名冲突：{alias}")
                targets[alias] = entry.zh

    @cached_property
    def base_identity(self):
        return replace(self, entries=()).identity

    @property
    def default_prefix(self):
        hy = is_hy(self.model, self.profile)
        if self.mode == "general":
            return GENERAL_HY_PREFIX if hy else GENERAL_PREFIX
        return HY_PREFIX if hy else OFFICIAL_PREFIX

    @cached_property
    def identity(self):
        entries = (
            [
                (entry.ja, entry.zh, entry.category, entry.aliases, entry.match)
                for entry in self.entries
            ]
            if self.mode == "umamusume"
            else []
        )
        return fingerprint(
            [
                "translation-policy-v2",
                OUTPUT_VERSION,
                self.model,
                self.prompt_prefix,
                self.game_style,
                self.default_prefix,
                HY_STYLE if is_hy(self.model, self.profile) and self.mode == "umamusume" else "",
                self.mode,
                OFFICIAL_PREFIX,
                self.style if self.mode == "umamusume" else "",
                entries,
                8,
                256,
            ] + ([PROMPT_TASK_VERSION] if self.mode == "umamusume" else [])
            + ([HY_CONSTRAINT_VERSION] if self.mode == "umamusume" else [])
        )

    def exact(self, text):
        if self.mode == "general":
            return None
        text = normalize(text)
        if self.index is not None:
            return self.index.exact.get(text)
        return next(
            (
                entry.zh
                for entry in self.entries
                if text == entry.ja or text in entry.aliases
            ),
            None,
        )

    def prepare(self, text):
        if self.mode == "general":
            return TranslationContext(text, self.identity, (self.prompt_prefix if self.prompt_prefix is not None else self.default_prefix) + text, ())
        with measure_stage("term_match_ms"):
            selected, block = self._select_terms(text)
        hints = source_constraints(text, selected)
        task = prompt_task(text, mode=self.mode, terms=selected, hints=hints,
                           custom=self.prompt_prefix is not None or self.game_style is not None
                           or self.style != GAME_STYLE)
        hy = is_hy(self.model, self.profile)
        if task == "short":
            return TranslationContext(text, self.identity, (HY_PREFIX if hy else OFFICIAL_PREFIX) + text,
                                      (), task=task)
        constraints = "语义：\n" + "".join(f"{ja} 翻译成 {zh}\n" for ja, zh in hints) if hints else ""
        if hy:
            terms = "术语：\n" + "".join(f"{term.ja} 翻译成 {term.zh}\n" for term in selected) if selected else ""
            style = HY_STYLE if self.game_style is None else self.game_style
            prefix = ((HY_PREFIX)
                      if self.prompt_prefix is None else self.prompt_prefix)
            prompt = terms + constraints + (f"风格：{style}\n" if style else "") + prefix + text
            return TranslationContext(text, self.identity, prompt, tuple(selected), semantic_hints=hints, task=task)
        instructions = ((self.style if self.game_style is None else self.game_style)
                        + ("Terminology:\n" + block if block else "") + constraints)
        if self.prompt_prefix is not None:
            return TranslationContext(text, self.identity, instructions + "\n" + self.prompt_prefix + text,
                                      tuple(selected), semantic_hints=hints, task=task)
        prefix = OFFICIAL_PREFIX
        return TranslationContext(text, self.identity, instructions + prefix + text,
                                  tuple(selected), semantic_hints=hints, task=task)

    def _select_terms(self, text):
        selected, occupied, block = [], [], ""
        indexed_spans = self.index.spans(text) if self.index is not None else None
        for entry in (self.index.candidates(indexed_spans) if self.index is not None else
                      sorted(self.entries, key=lambda item: (-len(item.ja), item.ja))):
            if entry.match == "exact" and normalize(text) != entry.ja:
                continue
            spans = indexed_spans.get(entry.ja, ()) if indexed_spans is not None else [
                (match.start(), match.end())
                for match in re.finditer(re.escape(entry.ja), text)
            ]
            available = [
                span
                for span in spans
                if not any(span[0] < used[1] and used[0] < span[1] for used in occupied)
            ]
            # Short nicknames are exact-only; never match them inside ordinary words.
            if not available:
                continue
            occupied.extend(available)
            mapping = entry.mapping()
            if len(selected) < 8 and len(block) + len(mapping) <= 256:
                selected.append(entry)
                block += mapping
        return selected, block


def load_policy(
    mode="umamusume",
    *,
    builtin=ROOT / "config/glossary_ja_zh.json",
    overrides=ROOT / "data/term-overrides.json",
    model=DEFAULT_MODEL,
    profile="auto",
):
    builtin, overrides = Path(builtin), Path(overrides)
    if mode == "general":
        return TranslationPolicy("general", model=model, profile=profile)
    data = json.loads(builtin.read_text(encoding="utf-8-sig"))
    entries = parse_entries(data)
    if overrides.is_file():
        personal = json.loads(overrides.read_text(encoding="utf-8-sig"))
        entries.update(
            parse_entries(personal, personal=True)
        )
        for key in disabled_entries(personal):
            entries.pop(key, None)
    from .term_index import TermIndex

    terms = tuple(sorted(entries.values(), key=lambda item: item.ja))
    return TranslationPolicy(mode, terms, model=model, profile=profile, index=TermIndex(terms))


def disabled_entries(data):
    values = data.get("disabled", [])
    if not isinstance(values, list):
        raise ValueError("disabled 须为日文列表")
    return {_string(value, "disabled") for value in values}
