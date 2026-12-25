import hashlib
import json
import shutil
import threading
import time

import httpx
import pytest

from umaocr import model_download, model_import
from umaocr.core import ROOT, load_settings, save_settings
from umaocr.engine import Engine
from umaocr.glossary import Term, TranslationPolicy
from umaocr.model_config import DEFAULT_MODEL, options, profile_for
from umaocr.model_presets import (
    apply_preset,
    read_presets,
    validate_preset,
    write_presets,
)
from umaocr.reset import SETTINGS, USER_DATA, reset_user_data


@pytest.fixture
def engine(tmp_path):
    (tmp_path / "config").mkdir()
    for name in ("development.yaml", "menu_ja_zh.json"):
        shutil.copy(ROOT / "config" / name, tmp_path / "config")
    instance = Engine(load_settings(tmp_path), lambda event: None, root=tmp_path)
    yield instance
    instance.shutdown()


@pytest.fixture
def download_fixture(monkeypatch):
    content = b"GGUF" + b"fixture model" * 100
    digest = hashlib.sha256(content).hexdigest()
    monkeypatch.setattr(model_download, "SIZE", len(content))
    monkeypatch.setattr(model_download, "BUILTIN_SHA256", digest)
    monkeypatch.setattr(model_import, "BUILTIN_SHA256", digest)
    return content


def wait_for(predicate):
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("operation did not finish")


@pytest.mark.parametrize("source", list(model_download.SOURCES))
def test_all_download_sources_resume_and_verify(tmp_path, download_fixture, source):
    content = download_fixture
    path = tmp_path / model_download.NAME
    partial = path.with_suffix(".gguf.part")
    partial.write_bytes(content[:9])
    requests, progress = [], []

    def handle(request):
        requests.append(request)
        assert request.headers["range"] == "bytes=9-"
        assert str(request.url) == model_download.SOURCES[source][1]
        return httpx.Response(206, headers={"content-range": f"bytes 9-{len(content) - 1}/{len(content)}"}, content=content[9:])

    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        model_download.download(path, source, client=client, progress=progress.append)
    assert path.read_bytes() == content and not partial.exists()
    assert len(requests) == 1 and progress


@pytest.mark.parametrize("failure", ["range", "size", "digest", "http", "timeout"])
def test_failed_download_never_registers_or_replaces(tmp_path, download_fixture, failure):
    content = download_fixture
    path = tmp_path / model_download.NAME
    partial = path.with_suffix(".gguf.part")
    partial.write_bytes(content[:9])

    def handle(request):
        if failure == "timeout":
            raise httpx.ReadTimeout("timeout")
        if failure == "http":
            return httpx.Response(503)
        headers = {"content-range": f"bytes 9-{len(content) - 1}/{len(content)}"}
        if failure == "range":
            headers["content-range"] = f"bytes 0-{len(content) - 1}/{len(content)}"
        payload = content[9:]
        if failure == "size":
            payload += b"extra"
        if failure == "digest":
            payload = b"X" * len(payload)
        return httpx.Response(206, headers=headers, content=payload)

    with httpx.Client(transport=httpx.MockTransport(handle)) as client, pytest.raises((ValueError, httpx.HTTPError)):
        model_download.download(path, client=client)
    assert not path.exists() and partial.exists()
    assert not model_import.read_registry(tmp_path)


def test_download_cancel_keeps_partial_and_valid_existing_never_contacts_network(tmp_path, download_fixture):
    content = download_fixture
    path = tmp_path / model_download.NAME
    partial = path.with_suffix(".gguf.part")
    partial.write_bytes(content[:9])

    def check():
        raise model_import.ImportCancelled("cancel")

    with pytest.raises(model_import.ImportCancelled):
        model_download.download(path, check=check)
    assert partial.read_bytes() == content[:9]
    path.write_bytes(content)
    with httpx.Client(transport=httpx.MockTransport(lambda r: pytest.fail("network"))) as client:
        model_download.download(path, client=client)
    path.write_bytes(b"GGUFbad")
    with pytest.raises(ValueError):
        model_download.download(path)
    assert path.read_bytes() == b"GGUFbad"


def test_builtin_external_path_and_clear_tombstone(tmp_path, download_fixture):
    source = tmp_path / "external.gguf"
    source.write_bytes(download_fixture)
    importer = model_import.LocalModelImporter(root=tmp_path, builtin=True)
    name, record = importer.run(source)
    assert name == DEFAULT_MODEL and record["profile"] == "hy"
    assert model_import.model_path(DEFAULT_MODEL, tmp_path) == source
    source.write_bytes(b"GGUFwrong")
    with pytest.raises(ValueError, match="SHA-256"):
        importer.run(source)
    assert model_import.read_registry(tmp_path)[name] == record


def test_clear_builtin_preserves_default_file_and_disables_discovery(engine):
    path = engine.root / model_import.BUILTIN_PATH
    path.parent.mkdir(parents=True)
    path.write_bytes(b"GGUFfixture")
    assert engine.model_available()
    engine._remove_local_model(DEFAULT_MODEL)
    assert not engine.model_available() and path.exists()
    assert model_import.read_registry(engine.root)[DEFAULT_MODEL]["disabled"]


def test_missing_model_does_not_construct_translator(engine, monkeypatch):
    from umaocr import translation

    monkeypatch.setattr(translation, "LlamaAdapter", lambda *a, **k: pytest.fail("created"))
    assert not engine.model_available()
    engine.request_model("load")
    assert engine.model_state == "unloaded" and engine.model_commands.empty()


def test_preset_per_model_overwrite_defaults_and_restart(engine, tmp_path):
    path = tmp_path / "preset.json"
    path.write_text(json.dumps({"version": 1, "name": "自定义", "profile": "hy", "prompt_prefix": "只翻译：\n", "game_style": "简洁", "parameters": {"temperature": 0.2, "num_ctx": 8192}}), encoding="utf-8")
    engine.cache.correct("テスト", "人工修正")
    old_identity = engine.base_policy_id
    engine.import_model_preset(DEFAULT_MODEL, path)
    settings = engine.config["translation"]
    assert options(settings)["temperature"] == 0.2 and options(settings)["num_ctx"] == 8192
    assert engine.base_policy_id != old_identity
    assert engine.policy.prepare("テスト").prompt.endswith("只翻译：\nテスト")
    assert "简洁" in engine.policy.prepare("テスト").prompt
    assert engine.cache.lookup("テスト", "anything")[0] == "人工修正"
    assert load_settings(tmp_path)["translation"]["model_presets"] == settings["model_presets"]
    path.write_text('{"version":1,"profile":"generic"}', encoding="utf-8")
    engine.import_model_preset(DEFAULT_MODEL, path)
    assert options(settings)["temperature"] == 0 and profile_for(settings) == "generic"
    assert engine.policy.prompt_prefix is None
    before = (tmp_path / "data/model-presets.json").read_bytes()
    path.write_text('{"version":2,"profile":"hy"}', encoding="utf-8")
    with pytest.raises(ValueError):
        engine.import_model_preset(DEFAULT_MODEL, path)
    assert (tmp_path / "data/model-presets.json").read_bytes() == before


@pytest.mark.parametrize("parameters", [{"temperature": True}, {"num_ctx": 4096.5}, {"top_p": 2}, {"temperature": float("nan")}, {"unknown": 1}])
def test_preset_rejects_invalid_parameters(parameters):
    with pytest.raises(ValueError):
        validate_preset({"version": 1, "profile": "hy", "parameters": parameters})


def test_preset_prompt_retains_terms_source_constraints_and_mode():
    preset = validate_preset({"version": 1, "profile": "hy", "prompt_prefix": "译文：", "game_style": "自然"})
    settings = {"model": DEFAULT_MODEL, "model_presets": {DEFAULT_MODEL: preset}}
    policy = apply_preset(TranslationPolicy("umamusume", (Term("スキル", "技能", "基础"),)), settings)
    context = policy.prepare("スキルは30以上")
    assert "スキル 翻译成 技能" in context.prompt and context.semantic_hints
    assert context.prompt.endswith("译文：スキルは30以上")
    general = apply_preset(TranslationPolicy("general"), settings).prepare("スキルは30以上")
    assert general.prompt == "译文：スキルは30以上" and not general.terms


def test_download_source_persists_and_reset_defaults(engine):
    engine.config["translation"]["download_source"] = "hf-mirror"
    save_settings(engine.config, engine.root)
    assert load_settings(engine.root)["translation"]["download_source"] == "hf-mirror"
    reset_user_data(engine.root)
    assert load_settings(engine.root)["translation"]["download_source"] == "modelscope"


@pytest.mark.parametrize("all_data", [False, True])
def test_reset_whitelist_preserves_assets_and_never_revives_legacy(tmp_path, all_data):
    data = tmp_path / "data"
    data.mkdir()
    for name in (*SETTINGS, *USER_DATA, "unrelated.json", "original.gguf"):
        (data / name).write_bytes(b"keep or reset")
    outside = tmp_path / ".models/ocr.bin"
    outside.parent.mkdir()
    outside.write_bytes(b"model")
    reset_user_data(tmp_path, all_data=all_data)
    assert all(not (data / name).exists() for name in SETTINGS)
    assert all((data / name).exists() != all_data for name in USER_DATA)
    assert (data / "original.gguf").read_bytes() == b"keep or reset" and outside.exists()
    assert (data / "unrelated.json").exists()
    if all_data:
        assert model_import.read_registry(tmp_path) == {}


def test_reset_rollback_on_file_lock(tmp_path, monkeypatch):
    from pathlib import Path

    data = tmp_path / "data"
    data.mkdir()
    for name in SETTINGS:
        (data / name).write_bytes(name.encode())
    original = Path.unlink

    def unlink(path, *args, **kwargs):
        if path == data / SETTINGS[1]:
            raise PermissionError("locked")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", unlink)
    with pytest.raises(PermissionError):
        reset_user_data(tmp_path)
    assert all((data / name).read_bytes() == name.encode() for name in SETTINGS)


def test_remove_loaded_model_releases_before_registry_change(engine):
    records = {"custom": {"source": "missing.gguf", "profile": "generic"}}
    model_import.write_registry(records, engine.root)
    engine.model_sources["custom"] = "missing.gguf"
    engine.select_model("custom")
    released = []

    class Translator:
        def __init__(self, settings, timeout):
            pass

        def unload(self):
            assert model_import.read_registry(engine.root) == records
            released.append(True)

        def list_models(self):
            return [{"name": DEFAULT_MODEL}]

        def close(self):
            pass

    engine.translator_factory = Translator
    engine.model_state = "loaded"
    worker = threading.Thread(target=engine._translation_loop)
    engine.threads.append(worker)
    worker.start()
    engine.request_model_remove("custom")
    wait_for(lambda: engine.model_state == "unloaded")
    assert released and model_import.read_registry(engine.root) == {}


def test_preset_write_failure_retains_memory_and_file(engine, tmp_path, monkeypatch):
    from umaocr import model_presets

    preset = validate_preset({"version": 1, "profile": "hy"})
    write_presets(tmp_path, {DEFAULT_MODEL: preset})
    before = read_presets(tmp_path)
    path = tmp_path / "preset.json"
    path.write_text('{"version":1,"profile":"generic"}', encoding="utf-8")
    identity = engine.base_policy_id
    monkeypatch.setattr(model_presets, "atomic_write", lambda *a: (_ for _ in ()).throw(OSError("denied")))
    with pytest.raises(OSError):
        engine.import_model_preset(DEFAULT_MODEL, path)
    assert read_presets(tmp_path) == before and engine.base_policy_id == identity


def test_preset_other_model_isolation_and_old_context_rejected(engine, tmp_path):
    path = tmp_path / "preset.json"
    path.write_text('{"version":1,"profile":"hy","prompt_prefix":"新前缀："}', encoding="utf-8")
    old_context = engine._translation_context("新しい文章")
    engine.model_sources["other"] = "missing.gguf"
    identity = engine.base_policy_id
    engine.import_model_preset("other", path)
    assert engine.base_policy_id == identity
    assert engine._context_current("新しい文章", old_context)
    engine.import_model_preset(DEFAULT_MODEL, path)
    assert not engine._context_current("新しい文章", old_context)
    assert len(engine.config["translation"]["model_presets"]) == 2
    engine.model_state = "loaded"
    with pytest.raises(ValueError, match="释放"):
        engine.import_model_preset(DEFAULT_MODEL, path)
    engine.model_state = "unloaded"


def test_remove_release_failure_keeps_registry(engine):
    records = {"custom": {"source": "missing.gguf", "profile": "generic"}}
    model_import.write_registry(records, engine.root)
    engine.model_sources["custom"] = "missing.gguf"
    engine.select_model("custom")

    class Translator:
        def __init__(self, settings, timeout):
            pass

        def unload(self):
            raise RuntimeError("release failed")

        def close(self):
            pass

    engine.translator_factory = Translator
    engine.model_state = "loaded"
    worker = threading.Thread(target=engine._translation_loop)
    engine.threads.append(worker)
    worker.start()
    engine.request_model_remove("custom")
    wait_for(lambda: engine.model_state == "unload_failed")
    assert model_import.read_registry(engine.root) == records
    assert engine.config["translation"]["model"] == "custom"


def test_download_cancellation_during_stream_then_resume_with_other_source(tmp_path, download_fixture):
    path = tmp_path / model_download.NAME
    cancelled = threading.Event()
    content = download_fixture

    class Stream(httpx.SyncByteStream):
        def __iter__(self):
            yield content[:9]
            cancelled.set()
            yield content[9:]

    def check():
        if cancelled.is_set():
            raise model_import.ImportCancelled("cancelled")

    with httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(200, stream=Stream()))) as client:
        with pytest.raises(model_import.ImportCancelled):
            model_download.download(path, "modelscope", client=client, check=check)
    partial = path.with_suffix(".gguf.part")
    assert not path.exists() and partial.read_bytes() == content[:9]

    def resumed(request):
        assert request.headers["range"] == "bytes=9-"
        return httpx.Response(206, headers={"content-range": f"bytes 9-{len(content) - 1}/{len(content)}"}, content=content[9:])

    with httpx.Client(transport=httpx.MockTransport(resumed)) as client:
        model_download.download(path, "hf-mirror", client=client)
    assert path.read_bytes() == content


def test_import_settings_failure_rolls_back_registry(engine, tmp_path, monkeypatch):
    from umaocr import engine as engine_module

    source = tmp_path / "file.gguf"
    source.write_bytes(b"GGUFfixture")
    before = engine.config["translation"]["model"]
    engine.request_model_import(source)
    monkeypatch.setattr(engine_module, "save_settings", lambda *a, **k: (_ for _ in ()).throw(OSError("save failed")))
    with pytest.raises(OSError):
        engine._import_local_model(None, source)
    assert model_import.read_registry(tmp_path) == {}
    assert engine.config["translation"]["model"] == before and source.exists()


@pytest.mark.parametrize("cancel", [False, True])
def test_download_worker_registers_only_on_success_without_loading(engine, download_fixture, monkeypatch, cancel):
    path = engine.root / "download" / model_download.NAME
    path.parent.mkdir()
    path.write_bytes(download_fixture)
    engine.model_sources["previous"] = "missing.gguf"
    engine.select_model("previous")

    def download(destination, source, **kwargs):
        assert destination == path and source == "modelscope"
        if cancel:
            engine.cancel_model_import()
        kwargs["check"]()
        return path

    monkeypatch.setattr(model_download, "download", download)
    worker = threading.Thread(target=engine._translation_loop)
    engine.threads.append(worker)
    worker.start()
    engine.request_model_import(path.parent, download_source="modelscope")
    wait_for(lambda: engine.model_state == "unloaded")
    assert not engine.online and not engine.service_used
    if cancel:
        assert not model_import.read_registry(engine.root)
        assert engine.config["translation"]["model"] == "previous"
    else:
        assert engine.config["translation"]["model"] == DEFAULT_MODEL
        assert model_import.model_path(DEFAULT_MODEL, engine.root) == path
        assert load_settings(engine.root)["translation"]["model"] == DEFAULT_MODEL


def test_detection_finds_renamed_internal_model_and_ignores_environment(tmp_path, download_fixture):
    environment = tmp_path / ".venv/models"
    environment.mkdir(parents=True)
    (environment / "ignored.gguf").write_bytes(download_fixture)
    detector = model_import.BuiltinModelDetector(root=tmp_path, builtin=True)
    with pytest.raises(ValueError, match="未找到"):
        detector.run(tmp_path)
    project = tmp_path / ".models/translation"
    project.mkdir(parents=True)
    (project / "wrong.gguf").write_bytes(b"GGUFwrong")
    target = project / "renamed.gguf"
    target.write_bytes(download_fixture)
    name, record = detector.run(tmp_path)
    assert name == DEFAULT_MODEL and record["source"] == str(target.resolve())
    assert model_import.model_path(DEFAULT_MODEL, tmp_path) == target.resolve()


def test_detection_cancel_keeps_registry(tmp_path):
    records = {"existing": {"source": "missing.gguf", "profile": "generic"}}
    model_import.write_registry(records, tmp_path)
    detector = model_import.BuiltinModelDetector(root=tmp_path, builtin=True)
    detector.cancel()
    with pytest.raises(model_import.ImportCancelled):
        detector.run(tmp_path)
    assert model_import.read_registry(tmp_path) == records


@pytest.mark.parametrize("name", ["hy-mt2:1.8b-q4_k_m", "hy-mt2:1.8b-q6_k", "hy-mt2:1.8b-q8_0",
                                  "hy-mt2:7b-q4_k_m", "hy-mt2:7b-q6_k", "hy-mt2:7b-q8_0"])
def test_six_tier_worker_selects_requested_model_without_loading(engine, download_fixture, monkeypatch, name):
    from dataclasses import replace

    from umaocr.builtin_models import BUILTINS

    content = download_fixture
    spec = replace(BUILTINS[name], size=len(content), sha256=hashlib.sha256(content).hexdigest())
    monkeypatch.setitem(BUILTINS, name, spec)
    path = engine.root / spec.path
    path.parent.mkdir(parents=True)
    path.write_bytes(content)
    def download(destination, source, **kwargs):
        assert destination == path and kwargs["model"] == name
        kwargs["check"]()
        return path
    monkeypatch.setattr(model_download, "download", download)
    worker = threading.Thread(target=engine._translation_loop)
    engine.threads.append(worker)
    worker.start()
    engine.request_model_import(path.parent, download_source="modelscope", builtin_model=name)
    wait_for(lambda: engine.model_state == "unloaded")
    assert engine.config["translation"]["model"] == name
    assert load_settings(engine.root)["translation"]["model"] == name
    assert not engine.online and not engine.service_used
    assert model_import.model_path(name, engine.root) == path
