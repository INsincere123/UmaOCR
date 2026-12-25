"""Snapshot-local multi-pattern search; selection semantics belong to callers."""

from collections import defaultdict
from types import MappingProxyType

from .core import fingerprint, normalize


def automaton(words):
    try:
        import ahocorasick
    except ImportError as error:
        raise RuntimeError("缺少术语索引依赖，请运行 Prepare-Environment.bat -MainDependenciesOnly") from error
    result = ahocorasick.Automaton()
    for word in words:
        if word:
            result.add_word(word, word)
    if len(result):
        result.make_automaton()
    return result


class TermIndex:
    def __init__(self, entries):
        self.entries = tuple(entries)
        entries = self.entries
        self.ordered = tuple(sorted(entries, key=lambda item: (-len(item.ja), item.ja)))
        self.rank = {term.ja: number for number, term in enumerate(self.ordered)}
        self.by_source = {term.ja: term for term in entries}
        self.exact = {}
        for term in entries:
            for source in (term.ja, *term.aliases):
                self.exact.setdefault(source, term.zh)
        self.exact = MappingProxyType(self.exact)
        self.rank = MappingProxyType(self.rank)
        self.by_source = MappingProxyType(self.by_source)
        self._automaton = automaton(dict.fromkeys(term.ja for term in entries))

    def spans(self, text):
        found = defaultdict(list)
        if len(self._automaton):
            for end, word in self._automaton.iter(text):
                start = end + 1 - len(word)
                # re.finditer's per-pattern matches do not overlap each other.
                if not found[word] or start >= found[word][-1][1]:
                    found[word].append((start, end + 1))
        return found

    def candidates(self, found):
        return (self.by_source[key] for key in sorted(found, key=self.rank.__getitem__))


class DependencyIndex:
    def __init__(self, snapshot):
        from .dependencies import valid_snapshot

        self.snapshot = snapshot
        self.valid = valid_snapshot(snapshot)
        self.menu = dict(snapshot.get("menu", {}))
        self.exact = defaultdict(set)
        self.hashes = {}
        words = []
        if self.valid:
            for key, item in sorted(snapshot["terms"].items()):
                self.hashes[key] = fingerprint(item)
                for source in (key, *item["aliases"]):
                    self.exact[source].add(key)
                if item["match"] == "substring":
                    words.append(key)
        self._automaton = automaton(words)
        self.exact = MappingProxyType({key: frozenset(values) for key, values in self.exact.items()})
        self.hashes = MappingProxyType(self.hashes)
        self.menu = MappingProxyType(self.menu)

    def collect(self, mode, text):
        from .dependencies import DictionaryDependencies

        text = normalize(text)
        entries = []
        if text in self.menu:
            entries.append(("menu", text, fingerprint(self.menu[text])))
        if mode == "umamusume":
            if not self.valid:
                return DictionaryDependencies(mode, tuple(entries), False)
            keys = set(self.exact.get(text, ()))
            if len(self._automaton):
                keys.update(word for _, word in self._automaton.iter(text))
            entries.extend(("terms", key, self.hashes[key]) for key in sorted(keys))
        return DictionaryDependencies(mode, tuple(entries))
