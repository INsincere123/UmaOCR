"""GGUF path registry. Registration never copies, links, or downloads weights."""

import hashlib
import json
import os
import threading
from pathlib import Path

from .builtin_models import BUILTINS
from .core import ROOT
from .dictionary import atomic_write
from .model_config import DEFAULT_MODEL

BUILTIN_PATH = BUILTINS[DEFAULT_MODEL].path
BUILTIN_SHA256 = BUILTINS[DEFAULT_MODEL].sha256


class ImportCancelled(RuntimeError):
    pass


def read_registry(root=ROOT):
    path = root / "data/models.json"
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("version") != 1 or not isinstance(data.get("models"), dict):
            raise ValueError("本地模型记录格式无效")
        records = data["models"]
        for record in records.values():
            if not isinstance(record, dict) or not isinstance(record.get("source"), str) or record.get("profile") not in ("hy", "generic"):
                raise ValueError("本地模型记录格式无效")
        return records
    # Preserve legacy records; Modelfiles cannot be interpreted as GGUF.
    legacy = root / "data/local-models.json"
    data = json.loads(legacy.read_text(encoding="utf-8")) if legacy.exists() else {}
    return {name: {"source": item["source"], "profile": item.get("profile", "generic"),
                   "digest": "unverified", "fingerprint": "", "legacy": True}
            for name, item in data.items() if isinstance(item, dict) and isinstance(item.get("source"), str)
            and Path(item["source"]).suffix.lower() == ".gguf" and Path(item["source"]).is_file()}


def write_registry(records, root=ROOT):
    atomic_write(root / "data/models.json", json.dumps({"version": 1, "models": records}, ensure_ascii=False, indent=2).encode("utf-8"))


def builtin_files_present(root=ROOT):
    """Startup existence check only; full hashing stays in import/load workers."""
    root = Path(root)
    if any((root / spec.path).is_file() for spec in BUILTINS.values()):
        return True
    try:
        records = read_registry(root)
    except (OSError, ValueError):
        return False
    for name in BUILTINS:
        source = records.get(name, {}).get("source")
        if source:
            path = Path(source)
            if (path if path.is_absolute() else root / path).is_file():
                return True
    return False


def model_path(name, root=ROOT, *, records=None):
    if records is None:
        records = read_registry(root)
    record = records.get(name)
    if name in BUILTINS and record is None:
        path = root / BUILTINS[name].path
    else:
        if record is None or record.get("disabled"):
            raise ValueError("旧模型没有可用的 GGUF 路径，请重新选择本地 GGUF")
        path = Path(record["source"])
        if not path.is_absolute():
            path = root / path
    if not path.is_file():
        raise FileNotFoundError(f"模型文件不存在，请准备或重新选择：{path}")
    return path.resolve()


def inspect_gguf(path, check=lambda: None, progress=lambda text: None, *, allow_partial=False):
    path = Path(path).resolve(strict=True)
    if path.suffix.lower() != ".gguf" and not (allow_partial and path.name.endswith(".gguf.part")):
        raise ValueError("仅支持 GGUF 文件；Modelfile 请重新选择其原始 GGUF 权重")
    before = path.stat()
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        header = stream.read(4)
        if header != b"GGUF":
            raise ValueError("文件不是 GGUF 模型")
        digest.update(header)
        count, checkpoint = 4, 0
        while chunk := stream.read(4 * 1024 * 1024):
            check()
            digest.update(chunk)
            count += len(chunk)
            if count - checkpoint >= 256 * 1024 * 1024:
                progress(f"校验模型 {count / before.st_size:.0%}")
                checkpoint = count
    check()
    after = path.stat()
    if (before.st_size, before.st_mtime_ns, before.st_ino) != (after.st_size, after.st_mtime_ns, after.st_ino):
        raise RuntimeError("模型文件在校验期间发生变化，请重试")
    return digest.hexdigest()


class LocalModelImporter:
    def __init__(self, *, root=ROOT, stop=None, progress=lambda text: None, builtin=False, builtin_model=DEFAULT_MODEL):
        self.root, self.stop, self.progress = root, stop or threading.Event(), progress
        self.builtin = builtin
        if builtin_model not in BUILTINS:
            raise ValueError("未知内置模型档位")
        self.builtin_model = builtin_model
        self.cancel_event = threading.Event()
        self.tag = ""

    def cancel(self):
        self.cancel_event.set()

    def check(self):
        if self.stop.is_set() or self.cancel_event.is_set():
            raise ImportCancelled("本地模型登记已取消")

    def run(self, source, *, persist=True):
        path = Path(source).resolve(strict=True)
        self.progress("正在校验原始 GGUF；不会复制模型")
        digest = inspect_gguf(path, self.check, self.progress)
        if self.builtin and digest != (BUILTIN_SHA256 if self.builtin_model == DEFAULT_MODEL else BUILTINS[self.builtin_model].sha256):
            raise ValueError("内置 Hy-MT2 SHA-256 不符，请选择对应档位的文件")
        records = read_registry(self.root)
        record = {"source": str(path), "fingerprint": digest, "digest": digest, "profile": "generic"}
        self.tag = self.builtin_model if self.builtin else f"gguf:{digest}"
        existing = records.get(self.tag)
        if existing and not existing.get("disabled") and existing.get("fingerprint", digest) != digest:
            raise ValueError("模型身份冲突，请检查 data/models.json")
        if existing:
            record["profile"] = existing["profile"]
        if self.builtin:
            record["profile"] = "hy"
        records[self.tag] = record
        self.check()
        if persist:
            write_registry(records, self.root)
        return self.tag, record


class BuiltinModelDetector(LocalModelImporter):
    """Explicit project-local discovery; no traversal into environments or links."""

    def run(self, source, *, persist=True):
        root = Path(source).resolve(strict=True)
        candidates = []
        excluded = {".git", ".codebase-memory", "runtime", "__pycache__", "cache", "logs", "reports", "node_modules"}
        self.progress("正在查找项目内部的 GGUF 文件…")
        for directory, folders, files in os.walk(root, followlinks=False):
            self.check()
            folders[:] = [name for name in folders if name not in excluded and not name.startswith(".venv")
                          and not (Path(directory) / name).is_symlink() and not (Path(directory) / name).is_junction()]
            for name in files:
                path = Path(directory) / name
                if path.suffix.lower() == ".gguf" and not path.is_symlink() and path.resolve().is_relative_to(root):
                    candidates.append(path)
        spec = BUILTINS[self.builtin_model]
        candidates.sort(key=lambda path: (path != root / spec.path, path.name != spec.filename, str(path)))
        for path in candidates:
            self.check()
            self.progress(f"正在检测：{path.relative_to(root)}")
            try:
                digest = inspect_gguf(path, self.check, self.progress)
            except (OSError, ValueError):
                continue
            if digest == (BUILTIN_SHA256 if self.builtin_model == DEFAULT_MODEL else spec.sha256):
                return super().run(path, persist=persist)
        raise ValueError("项目内部未找到有效的所选内置 Hy-MT2 文件，请选择文件或下载")
