import hashlib
import json
import shutil
import threading
import time

import pytest

from umaocr.core import ROOT, load_settings
from umaocr.engine import Engine
from umaocr.model_import import (
    ImportCancelled,
    LocalModelImporter,
    model_path,
    read_registry,
)


def gguf(tmp_path, name="中文 模型.gguf", payload=b"GGUFfixture"):
    path = tmp_path / name
    path.write_bytes(payload)
    return path


def test_import_path_fingerprint_restart_and_no_copy(tmp_path):
    source = gguf(tmp_path)
    before = source.stat()
    name, record = LocalModelImporter(root=tmp_path).run(source)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    assert name == f"gguf:{digest}" and record["fingerprint"] == digest
    assert record["profile"] == "generic"
    assert model_path(name, tmp_path) == source.resolve()
    assert read_registry(tmp_path)[name] == record
    assert source.stat().st_ino == before.st_ino and source.stat().st_nlink == before.st_nlink
    assert list(tmp_path.rglob("*.gguf")) == [source]
    assert LocalModelImporter(root=tmp_path).run(source)[0] == name


@pytest.mark.parametrize("name,payload", [("Modelfile", b"FROM model.gguf"), ("bad.gguf", b"bad")])
def test_rejects_unsupported_or_invalid_file(tmp_path, name, payload):
    with pytest.raises(ValueError):
        LocalModelImporter(root=tmp_path).run(gguf(tmp_path, name, payload))
    assert not (tmp_path / "data/models.json").exists()


def test_cancel_keeps_registry_and_source(tmp_path):
    source = gguf(tmp_path)
    importer = LocalModelImporter(root=tmp_path)
    importer.cancel()
    with pytest.raises(ImportCancelled):
        importer.run(source)
    assert source.exists() and not (tmp_path / "data/models.json").exists()


def test_identity_conflict_is_not_overwritten(tmp_path):
    source = gguf(tmp_path)
    name, _ = LocalModelImporter(root=tmp_path).run(source)
    registry = tmp_path / "data/models.json"
    data = json.loads(registry.read_text(encoding="utf-8"))
    data["models"][name]["fingerprint"] = "different"
    registry.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="冲突"):
        LocalModelImporter(root=tmp_path).run(source)
    assert json.loads(registry.read_text(encoding="utf-8"))["models"][name]["fingerprint"] == "different"


def test_legacy_gguf_migrates_without_rewriting_legacy_or_hashing_on_ui(tmp_path):
    source = gguf(tmp_path)
    (tmp_path / "data").mkdir()
    legacy = tmp_path / "data/local-models.json"
    legacy.write_text(json.dumps({"old": {"source": str(source), "digest": "ollama-digest", "profile": "generic"},
                                 "modelfile": {"source": str(tmp_path / "Modelfile"), "profile": "generic"}}))
    content = legacy.read_bytes()
    records = read_registry(tmp_path)
    assert records["old"]["digest"] == "unverified" and "modelfile" not in records
    assert model_path("old", tmp_path) == source.resolve()
    assert legacy.read_bytes() == content


def test_engine_import_worker_selects_only_after_success(tmp_path):
    (tmp_path / "config").mkdir()
    shutil.copy(ROOT / "config/development.yaml", tmp_path / "config")
    shutil.copy(ROOT / "config/menu_ja_zh.json", tmp_path / "config")
    source = gguf(tmp_path)
    engine = Engine(load_settings(tmp_path), lambda event: None, root=tmp_path)
    worker = threading.Thread(target=engine._translation_loop)
    engine.threads.append(worker)
    worker.start()
    try:
        before = engine.config["translation"]["model"]
        engine.request_model_import(source)
        with pytest.raises(ValueError, match="卸载"):
            engine.request_model_import(source)
        deadline = time.monotonic() + 3
        while engine.model_state == "importing" and time.monotonic() < deadline:
            time.sleep(0.02)
        assert engine.model_state == "unloaded"
        name = engine.config["translation"]["model"]
        assert name != before and load_settings(tmp_path)["translation"]["model"] == name
        engine.request_model_import(tmp_path / "missing.gguf")
        deadline = time.monotonic() + 3
        while engine.model_state == "importing" and time.monotonic() < deadline:
            time.sleep(0.02)
        assert engine.config["translation"]["model"] == name
    finally:
        engine.shutdown()


@pytest.mark.parametrize("name", ["hy-mt2:1.8b-q4_k_m", "hy-mt2:1.8b-q6_k", "hy-mt2:1.8b-q8_0",
                                  "hy-mt2:7b-q4_k_m", "hy-mt2:7b-q6_k", "hy-mt2:7b-q8_0"])
def test_startup_detects_any_builtin_file_without_hashing(tmp_path, monkeypatch, name):
    from umaocr import model_import
    from umaocr.builtin_models import BUILTINS

    monkeypatch.setattr(model_import, "inspect_gguf", lambda *args: pytest.fail("startup must not hash weights"))
    path = tmp_path / BUILTINS[name].path
    path.parent.mkdir(parents=True)
    path.with_suffix(".gguf.part").write_bytes(b"partial")
    assert not model_import.builtin_files_present(tmp_path)
    path.write_bytes(b"GGUFfixture")
    assert model_import.builtin_files_present(tmp_path)


def test_startup_checks_registered_builtin_path_but_not_custom_models(tmp_path):
    from umaocr import model_import

    source = gguf(tmp_path, "renamed.gguf")
    model_import.write_registry({"gguf:custom": {"source": str(source), "profile": "generic"}}, tmp_path)
    assert not model_import.builtin_files_present(tmp_path)
    model_import.write_registry({"hy-mt2:1.8b-q6_k": {"source": str(source), "profile": "hy"}}, tmp_path)
    assert model_import.builtin_files_present(tmp_path)
    source.unlink()
    assert not model_import.builtin_files_present(tmp_path)
