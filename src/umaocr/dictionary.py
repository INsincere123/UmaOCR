"""Personal dictionary documents and semantic snapshots, without network access."""

import copy
import json
import os
import tempfile
from dataclasses import asdict
from pathlib import Path

from .core import fingerprint, normalize
from .glossary import TranslationPolicy, _string, disabled_entries, parse_entries


def read_document(path, default=None):
    if not path.exists() and default is not None:
        return copy.deepcopy(default)
    return json.loads(path.read_text(encoding="utf-8-sig"))


def atomic_write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def menu_entries(data):
    entries = data.get("entries") if isinstance(data, dict) else None
    if not isinstance(entries, dict):
        raise ValueError("菜单 entries 须为日中映射")
    result = {}
    for key, value in entries.items():
        key, value = _string(key, "ja"), _string(value, "zh")
        if key in result:
            raise ValueError(f"日文重复：{key}")
        result[key] = value
    return result


class DictionaryStore:
    def __init__(self, root, builtin):
        self.builtin = {"terms": builtin, "menu": root / "config/menu_ja_zh.json"}
        self.personal = {"terms": root / "data/term-overrides.json",
                         "menu": root / "data/menu-overrides.json"}

    def revision(self):
        # Include both layers: an importer may replace the builtin while editing.
        return fingerprint([path.read_bytes().hex() if path.exists() else None
                            for path in (*self.builtin.values(), *self.personal.values())])

    def documents(self, kind):
        default = {"entries": [] if kind == "terms" else {}}
        return (read_document(self.builtin[kind]),
                read_document(self.personal[kind], default))

    def effective(self, kind, builtin, personal):
        if kind == "terms":
            entries = parse_entries(builtin)
            entries.update(parse_entries(personal, personal=True))
        else:
            entries = menu_entries(builtin)
            entries.update(menu_entries(personal))
        for key in disabled_entries(personal):
            entries.pop(key, None)
        if kind == "terms":
            TranslationPolicy("umamusume", tuple(entries.values()))
        return entries

    def menu(self):
        builtin, personal = self.documents("menu")
        return self.effective("menu", builtin, personal)

    def snapshot(self):
        builtin, personal = self.documents("terms")
        entries = self.effective("terms", builtin, personal)
        # Category/source metadata does not affect the meaning of an existing correction.
        return {"menu": self.menu(), "terms": {
            key: {"ja": term.ja, "zh": term.zh, "aliases": list(term.aliases),
                  "match": term.match} for key, term in entries.items()}}

    def listing(self, kind):
        revision = self.revision()
        builtin, personal = self.documents(kind)
        self.effective(kind, builtin, personal)
        parse = (lambda data: parse_entries(data, personal=True)) if kind == "terms" else menu_entries
        base, overrides = parse(builtin), parse(personal)
        disabled = disabled_entries(personal)
        sources = ({normalize(item["ja"]): item.get("sources", [])
                    for item in builtin["entries"]} if kind == "terms" else {})
        rows = []
        for key in sorted(base.keys() | overrides.keys()):
            value = overrides.get(key, base.get(key))
            row = asdict(value) if kind == "terms" else {"ja": key, "zh": value}
            row.update(origin="个人覆盖" if key in base and key in overrides else
                       "个人新增" if key in overrides else "内置",
                       enabled=key not in disabled, builtin=key in base,
                       source=(sources.get(key, [])
                               if kind == "terms" else builtin.get("source", "内置菜单")))
            rows.append(row)
        if revision != self.revision():
            raise ValueError("词典已被其他操作修改，请刷新后重新编辑")
        return {"rows": rows, "revision": revision}

    def candidate(self, kind, action, key, entry, expected):
        if self.revision() != expected:
            raise ValueError("词典已被其他操作修改，请刷新后重新编辑")
        builtin, personal = self.documents(kind)
        candidate = copy.deepcopy(personal)
        disabled = disabled_entries(candidate)
        if kind == "terms":
            entries = {normalize(item["ja"]): item for item in candidate["entries"]}
            base = parse_entries(builtin)
        else:
            entries = dict(candidate["entries"])
            base = menu_entries(builtin)
        if action == "save":
            if kind == "terms":
                parsed = parse_entries({"entries": [entry]}, personal=True)
                value = asdict(next(iter(parsed.values())))
                value["aliases"] = list(value["aliases"])
                value["sources"] = entry.get("sources", entries.get(key, {}).get("sources", [{"review": "个人设置"}]))
                new_key = value["ja"]
            else:
                new_key = _string(entry.get("ja"), "ja")
                value = _string(entry.get("zh"), "zh")
            if new_key != key and (new_key in entries or new_key in base):
                raise ValueError(f"日文重复：{new_key}")
            if key and new_key != key:
                entries.pop(key, None)
                if key in base:
                    disabled.add(key)
            entries[new_key] = value
            disabled.discard(new_key)
        elif action == "delete":
            entries.pop(key, None)
            if key in base:
                disabled.add(key)
            else:
                disabled.discard(key)
        elif action == "restore":
            entries.pop(key, None)
            disabled.discard(key)
        else:
            raise ValueError("未知词典操作")
        candidate["entries"] = list(entries.values()) if kind == "terms" else entries
        candidate["disabled"] = sorted(disabled)
        self.effective(kind, builtin, candidate)
        equivalent = (parse_entries(candidate, personal=True) == parse_entries(personal, personal=True)
                      if kind == "terms" else menu_entries(candidate) == menu_entries(personal))
        if equivalent and disabled == disabled_entries(personal):
            return None
        return json.dumps(candidate, ensure_ascii=False, indent=2).encode("utf-8")


def affected_reason(old, new, text):
    """Conservative semantic impact, independent of prompt limits and model/mode."""
    text = normalize(text)
    if old is None:
        return "缺少此前词典快照，需重新核对"
    if any(not isinstance(state, dict) or
           any(not isinstance(state.get(kind), dict) for kind in ("menu", "terms"))
           for state in (old, new)):
        return "词典快照不完整，需重新核对"
    reasons = []
    for kind in ("menu", "terms"):
        before, after = old[kind], new[kind]
        for key in sorted(before.keys() | after.keys()):
            if before.get(key) == after.get(key):
                continue
            if kind == "menu":
                matches = text == key
            else:
                matches = any(
                    item and (text == key or text in item["aliases"] or
                              (item["match"] == "substring" and key in text))
                    for item in (before.get(key), after.get(key)))
            if matches:
                reasons.append(("菜单：" if kind == "menu" else "术语：") + key)
    return "、".join(reasons)
