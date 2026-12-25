"""Complete dictionary dependencies, independent of prompt truncation and selection."""

from dataclasses import dataclass

from .core import fingerprint, normalize


@dataclass(frozen=True)
class DictionaryDependencies:
    mode: str
    entries: tuple[tuple[str, str, str], ...] = ()
    complete: bool = True

    @property
    def signature(self):
        return fingerprint(["dictionary-dependencies-v1", self.mode, self.entries, self.complete])


def valid_snapshot(snapshot):
    if not isinstance(snapshot, dict) or not isinstance(snapshot.get("menu"), dict) or not isinstance(snapshot.get("terms"), dict):
        return False
    return (all(isinstance(key, str) and isinstance(value, str) for key, value in snapshot["menu"].items())
            and all(isinstance(key, str) and isinstance(value, dict)
                    and value.get("ja") == key and isinstance(value.get("zh"), str)
                    and value.get("match") in ("substring", "exact")
                    and isinstance(value.get("aliases"), list)
                    and all(isinstance(alias, str) for alias in value["aliases"])
                    for key, value in snapshot["terms"].items()))


def collect_dependencies(snapshot, mode, text, *, index=None):
    if index is not None and index.snapshot is snapshot:
        return index.collect(mode, text)
    text = normalize(text)
    if not isinstance(snapshot, dict) or not isinstance(snapshot.get("menu"), dict):
        return DictionaryDependencies(mode, complete=False)
    entries = []
    if text in snapshot["menu"]:
        entries.append(("menu", text, fingerprint(snapshot["menu"][text])))
    if mode == "umamusume":
        if not valid_snapshot(snapshot):
            return DictionaryDependencies(mode, tuple(entries), False)
        for key, item in sorted(snapshot["terms"].items()):
            if text == key or text in item["aliases"] or (item["match"] == "substring" and key in text):
                entries.append(("terms", key, fingerprint(item)))
    return DictionaryDependencies(mode, tuple(entries))
