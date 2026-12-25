import builtins
import random
from dataclasses import replace

import pytest

from umaocr.dependencies import collect_dependencies
from umaocr.glossary import Term, TranslationPolicy, load_policy
from umaocr.term_index import DependencyIndex, TermIndex


def snapshot(terms):
    return {"menu": {"戻る": "返回"}, "terms": {term.ja: {
        "ja": term.ja, "zh": term.zh, "aliases": list(term.aliases), "match": term.match} for term in terms}}


@pytest.mark.parametrize("text", ["aaaaa", "スキルPtとスキル", "別名", "前別名後", " 先行 \n",
                                      "先行の作戦", "ＡＢ AB ab", "戻る", "😀😀😀", "", "a\na"])
def test_index_preserves_exact_prompt_and_complete_dependencies(text):
    terms = (Term("aa", "甲", "test"), Term("aaa", "乙", "test"),
             Term("スキル", "技能", "test"), Term("スキルPt", "技能点", "test"),
             Term("先行", "先行", "test", ("別名",), "exact"),
             Term("ＡＢ", "全角", "test"), Term("AB", "大写", "test"), Term("😀😀", "笑脸", "test"))
    old = TranslationPolicy("umamusume", terms)
    new = replace(old, index=TermIndex(terms))
    data = snapshot(terms)
    assert new.exact(text) == old.exact(text)
    assert new.prepare(text) == old.prepare(text)
    assert collect_dependencies(data, "umamusume", text, index=DependencyIndex(data)) == collect_dependencies(data, "umamusume", text)


def test_random_overlapping_patterns_and_prompt_limits():
    rng = random.Random(42)
    words = sorted({"".join(rng.choices("abcあ😀", k=rng.randint(1, 7))) for _ in range(130)})
    terms = tuple(Term(word, "译文" + str(i), "test") for i, word in enumerate(words))
    old = TranslationPolicy("umamusume", terms)
    new = replace(old, index=TermIndex(terms))
    data = snapshot(terms)
    dependencies = DependencyIndex(data)
    for _ in range(100):
        text = "".join(rng.choices("abcあ😀", k=100))
        assert new.prepare(text) == old.prepare(text)
        assert len(new.prepare(text).terms) <= 8
        assert collect_dependencies(data, "umamusume", text, index=dependencies) == collect_dependencies(data, "umamusume", text)
    text = " ".join(words)
    assert len(collect_dependencies(data, "umamusume", text, index=dependencies).entries) > 8


def test_builtin_prompt_equivalence():
    new = load_policy()
    old = replace(new, index=None)
    for text in ("リバーさん、ありがとう！", "スキルPtを獲得した", "残り200m以下", "また走ろう。"):
        assert new.prepare(text) == old.prepare(text)
        assert new.identity == old.identity


def test_index_snapshot_does_not_mutate_old_and_metadata_keeps_dependencies():
    terms = (Term("スキル", "技能", "甲"),)
    old = snapshot(terms)
    old_index = DependencyIndex(old)
    new = snapshot((replace(terms[0], zh="技巧"),))
    new_index = DependencyIndex(new)
    assert old_index.collect("umamusume", "スキル") != new_index.collect("umamusume", "スキル")
    assert old_index.collect("umamusume", "スキル") == collect_dependencies(old, "umamusume", "スキル")
    invalid = {"menu": {}, "terms": None}
    assert not DependencyIndex(invalid).collect("umamusume", "文").complete


def test_missing_dependency_has_preparation_instructions(monkeypatch):
    original = builtins.__import__

    def importing(name, *args, **kwargs):
        if name == "ahocorasick":
            raise ImportError("missing")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", importing)
    with pytest.raises(RuntimeError, match="Prepare-Environment.bat -MainDependenciesOnly"):
        TermIndex(())
