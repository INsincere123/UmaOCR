from __future__ import annotations

import json
import sqlite3
import threading
from collections import OrderedDict
from pathlib import Path

from .core import fingerprint, normalize
from .dependencies import DictionaryDependencies, collect_dependencies, valid_snapshot
from .dictionary import affected_reason


class TranslationCache:
    def __init__(self, path: Path, glossary: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.connection = sqlite3.connect(path, check_same_thread=False, timeout=2)
        self.connection.executescript("""
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS translations(key TEXT PRIMARY KEY, original TEXT NOT NULL, translated TEXT NOT NULL, created TEXT DEFAULT CURRENT_TIMESTAMP);
            CREATE TABLE IF NOT EXISTS corrections(original TEXT PRIMARY KEY, translated TEXT NOT NULL, updated TEXT DEFAULT CURRENT_TIMESTAMP);
        """)
        self._migrate()
        self.glossary_data = json.loads(glossary.read_text(encoding="utf-8"))
        self.glossary = {
            normalize(key): value
            for key, value in self.glossary_data["entries"].items()
        }
        self.glossary_version = fingerprint(self.glossary_data)
        self.memory = OrderedDict()
        self.volatile = {}
        self.epoch = self.connection.execute("SELECT epoch FROM automatic_state WHERE id=1").fetchone()[0]

    def _migrate(self):
        with self.connection:
            columns = {row[1] for row in self.connection.execute("PRAGMA table_info(corrections)")}
            # Explicit transaction also covers ALTER TABLE on existing databases.
            self.connection.execute("BEGIN IMMEDIATE")
            for name, definition in (("revision", "INTEGER NOT NULL DEFAULT 1"),
                                     ("needs_review", "INTEGER NOT NULL DEFAULT 0"),
                                     ("reason", "TEXT NOT NULL DEFAULT ''")):
                if name not in columns:
                    self.connection.execute(f"ALTER TABLE corrections ADD COLUMN {name} {definition}")
            self.connection.execute("""CREATE TABLE IF NOT EXISTS correction_history(
                id INTEGER PRIMARY KEY, original TEXT NOT NULL, before_text TEXT,
                translated TEXT NOT NULL, action TEXT NOT NULL, reason TEXT NOT NULL DEFAULT '',
                created TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, revision INTEGER NOT NULL)""")
            self.connection.execute("CREATE INDEX IF NOT EXISTS history_original ON correction_history(original,id)")
            self.connection.execute("CREATE TABLE IF NOT EXISTS dictionary_state(id INTEGER PRIMARY KEY CHECK(id=1), snapshot TEXT NOT NULL)")
            self.connection.execute("""CREATE TABLE IF NOT EXISTS translation_metadata(
                key TEXT PRIMARY KEY, base_policy_id TEXT NOT NULL, mode TEXT NOT NULL,
                signature TEXT NOT NULL, dependencies TEXT NOT NULL, complete INTEGER NOT NULL,
                epoch INTEGER NOT NULL)""")
            self.connection.execute("""CREATE TABLE IF NOT EXISTS translation_dependencies(
                cache_key TEXT NOT NULL, kind TEXT NOT NULL, term TEXT NOT NULL,
                PRIMARY KEY(cache_key,kind,term))""")
            self.connection.execute("CREATE INDEX IF NOT EXISTS dependency_term ON translation_dependencies(kind,term)")
            self.connection.execute("CREATE TABLE IF NOT EXISTS automatic_state(id INTEGER PRIMARY KEY CHECK(id=1), epoch INTEGER NOT NULL)")
            self.connection.execute("INSERT OR IGNORE INTO automatic_state(id,epoch) VALUES(1,0)")
            self.connection.execute("""INSERT INTO correction_history(original,before_text,translated,action,reason,created,revision)
                SELECT c.original,NULL,c.translated,'历史起始记录','更早历史不可追溯',c.updated,c.revision
                FROM corrections c WHERE NOT EXISTS(
                    SELECT 1 FROM correction_history h WHERE h.original=c.original)""")

    def key(self, text, digest, target="zh-Hans", *, policy_version=None, dependencies=None):
        if dependencies is not None:
            return "v3:" + fingerprint([normalize(text), target, digest, policy_version,
                                        dependencies.signature, self.epoch])
        return fingerprint(
            [
                normalize(text),
                target,
                digest,
                policy_version or "translategemma-official-v1",
                self.glossary_version,
            ]
        )

    def lookup(self, text, key, *, exact_term=None, dependency_signature=None):
        text = normalize(text)
        with self.lock:
            correction = self.connection.execute(
                "SELECT translated,needs_review FROM corrections WHERE original=?", (text,)
            ).fetchone()
            if correction:
                return correction[0], "人工修正·待复核" if correction[1] else "人工修正"
            if text in self.glossary:
                return self.glossary[text], "菜单词典"
            if exact_term is not None:
                return exact_term, "赛马娘术语"
            if key in self.volatile and key in self.memory:
                _, context = self.volatile[key]
                if context.cache_epoch == self.epoch and (dependency_signature is None or context.dependencies.signature == dependency_signature):
                    self.memory.move_to_end(key)
                    return self.memory[key], "内存缓存"
            if key.startswith("v3:"):
                metadata = self.connection.execute(
                    "SELECT base_policy_id,mode,signature,dependencies,complete,epoch FROM translation_metadata WHERE key=?", (key,)).fetchone()
                if not self._valid_metadata(key, metadata) or (dependency_signature is not None and metadata[2] != dependency_signature):
                    return None
            if key in self.memory:
                self.memory.move_to_end(key)
                return self.memory[key], "内存缓存"
            row = self.connection.execute(
                "SELECT translated FROM translations WHERE key=?", (key,)
            ).fetchone()
            if row:
                self._remember(key, row[0])
                return row[0], "SQLite 缓存"
        return None

    def _remember(self, key, translated):
        self.memory[key] = translated
        self.memory.move_to_end(key)
        while len(self.memory) > 2048:
            removed, _ = self.memory.popitem(last=False)
            self.volatile.pop(removed, None)

    def remember_transient(self, key, text, translated, context):
        with self.lock:
            if context.dependencies is not None and context.dependencies.complete and context.cache_epoch == self.epoch:
                self._remember(key, translated)
                self.volatile[key] = (normalize(text), context)

    def store(self, key, text, translated, *, context=None, only_if_absent=False):
        if not translated.strip():
            raise ValueError("空译文不能写入缓存")
        with self.lock, self.connection:
            if key.startswith("v3:"):
                if (context is None or context.dependencies is None or not context.dependencies.complete
                        or normalize(context.text) != normalize(text)
                        or not context.base_policy_id or context.cache_epoch != self.epoch):
                    raise ValueError("新自动缓存需要当前完整依赖与策略信息")
            values = (key, normalize(text), translated)
            if only_if_absent:
                # A late result must leave both newer metadata and memory untouched.
                if key in self.memory or not self.connection.execute(
                    "INSERT INTO translations(key,original,translated) VALUES(?,?,?) ON CONFLICT(key) DO NOTHING",
                    values,
                ).rowcount:
                    return
            else:
                self.connection.execute(
                    "INSERT OR REPLACE INTO translations(key,original,translated) VALUES(?,?,?)", values
                )
            if key.startswith("v3:"):
                dependencies = context.dependencies
                self.connection.execute("INSERT OR REPLACE INTO translation_metadata VALUES(?,?,?,?,?,?,?)",
                                        (key, context.base_policy_id, dependencies.mode, dependencies.signature,
                                         json.dumps(dependencies.entries, ensure_ascii=False), 1, self.epoch))
                self.connection.execute("DELETE FROM translation_dependencies WHERE cache_key=?", (key,))
                self.connection.executemany("INSERT INTO translation_dependencies VALUES(?,?,?)",
                                            [(key, kind, term) for kind, term, _ in dependencies.entries])
        with self.lock:
            self._remember(key, translated)
            self.volatile.pop(key, None)

    def _valid_metadata(self, key, row):
        if row is None or not row[0] or row[1] not in ("general", "umamusume") or row[4] != 1 or row[5] != self.epoch:
            return False
        try:
            entries = tuple(tuple(item) for item in json.loads(row[3]))
            if any(len(item) != 3 or item[0] not in ("terms", "menu") or not all(isinstance(value, str) for value in item) for item in entries):
                return False
            dependencies = DictionaryDependencies(row[1], entries)
            indexed = set(self.connection.execute("SELECT kind,term FROM translation_dependencies WHERE cache_key=?", (key,)))
            return dependencies.signature == row[2] and indexed == {(kind, term) for kind, term, _ in entries}
        except (ValueError, TypeError):
            return False

    def correction(self, text):
        with self.lock:
            row = self.connection.execute(
                "SELECT original,translated,updated,revision,needs_review,reason FROM corrections WHERE original=?",
                (normalize(text),)).fetchone()
            return dict(zip(("original", "translated", "updated", "revision", "needs_review", "reason"), row)) if row else None

    def corrections_for(self, texts):
        originals = list(dict.fromkeys(map(normalize, texts)))
        corrections = {}
        with self.lock:
            limit = self.connection.getlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER)
            for start in range(0, len(originals), limit):
                batch = originals[start:start + limit]
                placeholders = ",".join("?" for _ in batch)
                rows = self.connection.execute(
                    "SELECT original,translated,revision,needs_review,reason "
                    f"FROM corrections WHERE original IN ({placeholders})", batch,
                )
                for original, translated, revision, needs_review, reason in rows:
                    corrections[original] = dict(
                        translated=translated, revision=revision, needs_review=needs_review, reason=reason,
                    )
        return corrections

    def correct(self, text, translated, *, expected_revision=None, action="修改", reason=""):
        if not translated.strip():
            raise ValueError("请输入修正后的中文")
        text, translated = normalize(text), translated.strip()
        with self.lock, self.connection:
            current = self.correction(text)
            revision = current["revision"] if current else 0
            if expected_revision is not None and expected_revision != revision:
                raise ValueError("人工译文已变化，请刷新后重新编辑")
            if current and current["translated"] == translated and not current["needs_review"] and action == "修改":
                return revision
            revision += 1
            self.connection.execute(
                """INSERT INTO corrections(original,translated,revision) VALUES(?,?,?)
                ON CONFLICT(original) DO UPDATE SET translated=excluded.translated,
                revision=excluded.revision,needs_review=0,reason='',updated=CURRENT_TIMESTAMP""",
                (text, translated, revision),
            )
            self.connection.execute(
                "INSERT INTO correction_history(original,before_text,translated,action,reason,revision) VALUES(?,?,?,?,?,?)",
                (text, current["translated"] if current else None, translated, action, reason, revision))
            return revision

    def confirm(self, text, expected_revision):
        with self.lock:
            current = self.correction(text)
            if not current:
                raise ValueError("人工译文不存在")
            if current["revision"] != expected_revision:
                raise ValueError("人工译文已变化，请刷新后重新编辑")
            if current["needs_review"]:
                return self.correct(text, current["translated"], expected_revision=expected_revision,
                                    action="确认", reason=current["reason"])
            return current["revision"]

    def restore(self, text, history_id, expected_revision):
        with self.lock:
            row = self.connection.execute("SELECT translated FROM correction_history WHERE id=? AND original=?",
                                          (history_id, normalize(text))).fetchone()
            if not row:
                raise ValueError("历史版本不存在")
            return self.correct(text, row[0], expected_revision=expected_revision,
                                action="恢复", reason=f"恢复历史记录 {history_id}")

    def corrections_page(self, query="", review_only=False, offset=0, limit=50):
        with self.lock:
            rows = self.connection.execute("""SELECT original,translated,updated,revision,needs_review,reason
                FROM corrections WHERE (instr(original,?)>0 OR instr(translated,?)>0)
                AND (?=0 OR needs_review=1) ORDER BY updated DESC,original LIMIT ? OFFSET ?""",
                (query, query, int(review_only), limit, offset)).fetchall()
            return [dict(zip(("original", "translated", "updated", "revision", "needs_review", "reason"), row)) for row in rows]

    def history_page(self, text, offset=0, limit=50):
        with self.lock:
            rows = self.connection.execute("""SELECT id,original,before_text,translated,action,reason,created,revision
                FROM correction_history WHERE original=? ORDER BY id DESC LIMIT ? OFFSET ?""",
                (normalize(text), limit, offset)).fetchall()
            return [dict(zip(("id", "original", "before_text", "translated", "action", "reason", "created", "revision"), row)) for row in rows]

    def synchronize_dictionary(self, snapshot):
        with self.lock:
            with self.connection:
                self.connection.execute("BEGIN IMMEDIATE")
                stored_epoch = self.connection.execute("SELECT epoch FROM automatic_state WHERE id=1").fetchone()[0]
                row = self.connection.execute("SELECT snapshot FROM dictionary_state WHERE id=1").fetchone()
                try:
                    previous = json.loads(row[0]) if row else None
                except (ValueError, TypeError):
                    previous = None
                keys, fallback = self._invalidated_keys(previous, snapshot)
                if stored_epoch != self.epoch:
                    fallback = True
                    keys.update(row[0] for row in self.connection.execute("SELECT key FROM translations WHERE key LIKE 'v3:%'"))
                if fallback:
                    keys.update(key for key in self.memory if key.startswith("v3:"))
                changed = not row or previous != snapshot
                if not changed and not keys and not fallback:
                    return {"keys": (), "fallback": False, "epoch": self.epoch}
                if changed:
                    for text, translated, revision in self.connection.execute(
                            "SELECT original,translated,revision FROM corrections").fetchall():
                        try:
                            reason = affected_reason(previous, snapshot, text)
                        except (AttributeError, KeyError, TypeError):
                            reason = "此前词典快照不完整，需重新核对"
                        if reason:
                            self.connection.execute("UPDATE corrections SET needs_review=1,reason=?,revision=revision+1 WHERE original=?",
                                                    (reason, text))
                            self.connection.execute("INSERT INTO correction_history(original,before_text,translated,action,reason,revision) VALUES(?,?,?,?,?,?)",
                                                    (text, translated, translated, "待复核", reason, revision + 1))
                for key in keys:
                    self.connection.execute("DELETE FROM translation_dependencies WHERE cache_key=?", (key,))
                    self.connection.execute("DELETE FROM translation_metadata WHERE key=?", (key,))
                    self.connection.execute("DELETE FROM translations WHERE key=?", (key,))
                epoch = max(self.epoch, stored_epoch) + int(fallback)
                self.connection.execute("UPDATE automatic_state SET epoch=? WHERE id=1", (epoch,))
                self.connection.execute("INSERT OR REPLACE INTO dictionary_state(id,snapshot) VALUES(1,?)",
                                        (json.dumps(snapshot, ensure_ascii=False),))
            # No in-memory side effects until every SQL write, including review history, commits.
            self.epoch = epoch
            for key in keys:
                self.memory.pop(key, None)
                self.volatile.pop(key, None)
            return {"keys": tuple(keys), "fallback": fallback, "epoch": epoch}

    def _invalidated_keys(self, previous, snapshot):
        records = self.connection.execute("""SELECT t.key,t.original,m.base_policy_id,m.mode,
            m.signature,m.dependencies,m.complete,m.epoch FROM translations t
            LEFT JOIN translation_metadata m ON m.key=t.key WHERE t.key LIKE 'v3:%'""").fetchall()
        fallback = ((previous != snapshot and (not valid_snapshot(previous) or not valid_snapshot(snapshot)))
                    or any(not self._valid_metadata(row[0], row[2:]) for row in records))
        if fallback:
            return {row[0] for row in records} | self.volatile.keys(), True
        if previous == snapshot:
            return set(), False
        candidates = set()
        for kind in ("menu", "terms"):
            for term in previous[kind].keys() | snapshot[kind].keys():
                if previous[kind].get(term) != snapshot[kind].get(term):
                    candidates.update(row[0] for row in self.connection.execute(
                        "SELECT cache_key FROM translation_dependencies WHERE kind=? AND term=?", (kind, term)))
        keys = set()
        for key, original, _, mode, signature, *_ in records:
            # Raw text also finds newly introduced matches, including previously empty manifests.
            if (key in candidates or affected_reason(previous, snapshot, original)) and collect_dependencies(snapshot, mode, original).signature != signature:
                keys.add(key)
        for key, (original, context) in self.volatile.items():
            if collect_dependencies(snapshot, context.dependencies.mode, original).signature != context.dependencies.signature:
                keys.add(key)
        return keys, False

    def set_menu(self, entries):
        with self.lock:
            self.glossary = dict(entries)
            # Keep the legacy namespace for an unchanged bundled dictionary.
            effective = {normalize(key): value for key, value in self.glossary_data["entries"].items()}
            self.glossary_version = fingerprint(self.glossary_data if entries == effective else {"entries": entries})

    def close(self):
        with self.lock:
            self.connection.close()
