import hashlib
import subprocess
from dataclasses import replace

import httpx
import pytest

from umaocr import gpu_info, model_download, model_import
from umaocr.builtin_models import BUILTINS, recommended_model
from umaocr.model_config import DEFAULT_MODEL, options, profile_for


@pytest.mark.parametrize("memory,quant", [(0, "q4_k_m"), (4096, "q4_k_m"), (4097, "q6_k"),
                                         (8192, "q6_k"), (8193, "q8_0"), (24576, "q8_0")])
def test_recommendation_boundaries(memory, quant):
    assert recommended_model(memory) == "hy-mt2:1.8b-" + quant


def test_parse_gpu_csv_and_invalid_rows():
    assert gpu_info.parse_gpus('0, GPU-first, "NVIDIA, Test", 4096\n1, GPU-second, RTX, 8192')[0] == {
        "index": 0, "uuid": "GPU-first", "name": "NVIDIA, Test", "memory_mib": 4096}
    assert gpu_info.parse_gpus("header\n0, GPU-x, Test, N/A\n-1, GPU-x, Test, 4096\n0, unknown, Test, 4096") == []


@pytest.mark.parametrize("failure", ["missing", "timeout", "exit", "invalid"])
def test_driver_probe_failure_is_bounded_and_safe(monkeypatch, failure):
    monkeypatch.setattr(gpu_info.shutil, "which", lambda name: None if failure == "missing" else "nvidia-smi")
    monkeypatch.setattr(gpu_info.Path, "is_file", lambda path: False)
    def run(args, **kwargs):
        assert kwargs["timeout"] == 5 and kwargs["capture_output"]
        assert args[1:] == ["--query-gpu=index,uuid,name,memory.total", "--format=csv,noheader,nounits"]
        if failure == "timeout":
            raise subprocess.TimeoutExpired(args, 5)
        return subprocess.CompletedProcess(args, 1 if failure == "exit" else 0, "invalid", "")
    monkeypatch.setattr(gpu_info.subprocess, "run", run)
    assert gpu_info.detect_gpus() == []


@pytest.mark.parametrize("name", list(BUILTINS))
@pytest.mark.parametrize("source", list(model_download.SOURCES))
def test_each_tier_download_resume_verify_and_register(tmp_path, monkeypatch, name, source):
    original = BUILTINS[name]
    data = b"GGUF" + name.encode() * 20
    digest = hashlib.sha256(data).hexdigest()
    spec = replace(original, size=len(data), sha256=digest)
    monkeypatch.setitem(BUILTINS, name, spec)
    if name == DEFAULT_MODEL:
        monkeypatch.setattr(model_download, "SIZE", len(data))
        monkeypatch.setattr(model_download, "BUILTIN_SHA256", digest)
        monkeypatch.setattr(model_import, "BUILTIN_SHA256", digest)
    path = tmp_path / spec.path
    path.parent.mkdir(parents=True)
    path.with_suffix(".gguf.part").write_bytes(data[:7])
    def handle(request):
        assert str(request.url) == original.url(source)
        assert request.headers["range"] == "bytes=7-"
        return httpx.Response(206, content=data[7:], headers={"content-range": f"bytes 7-{len(data)-1}/{len(data)}"})
    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        model_download.download(path, source, model=name, client=client)
    tag, record = model_import.LocalModelImporter(root=tmp_path, builtin=True, builtin_model=name).run(path)
    assert tag == name and record["profile"] == "hy"
    assert model_import.model_path(tag, tmp_path) == path.resolve()
    assert profile_for({"model": name}) == "hy"
    settings = {"model": name, "num_ctx": 4096, "num_predict": 512, "temperature": 0}
    assert options(settings)["temperature"] == 0.7
    wrong = tmp_path / "wrong.gguf"
    wrong.write_bytes(b"GGUFother tier")
    with pytest.raises(ValueError, match="SHA-256"):
        model_import.LocalModelImporter(root=tmp_path, builtin=True, builtin_model=name).run(wrong)
    assert model_import.read_registry(tmp_path)[name] == record
    assert model_import.BuiltinModelDetector(root=tmp_path, builtin=True, builtin_model=name).run(tmp_path)[0] == name


def test_all_tiers_have_distinct_identity_and_exact_filenames():
    assert len(BUILTINS) == 6
    assert len({spec.path for spec in BUILTINS.values()}) == 6
    assert len({spec.sha256 for spec in BUILTINS.values()}) == 6
    assert BUILTINS["hy-mt2:7b-q6_k"].filename == "HY-MT2-7B-Q6_K.gguf"
    assert BUILTINS["hy-mt2:7b-q8_0"].filename == "HY-MT2-7B-Q8_0.gguf"
    assert BUILTINS[DEFAULT_MODEL].path == model_import.BUILTIN_PATH


@pytest.mark.parametrize("legacy,registered", [(False, False), (True, False), (False, True)])
def test_first_use_and_existing_model_selection_survive_restart(tmp_path, legacy, registered):
    import json
    import shutil

    from umaocr.core import ROOT, load_settings, save_settings

    (tmp_path / "config").mkdir()
    shutil.copy(ROOT / "config/development.yaml", tmp_path / "config")
    if registered:
        model_import.write_registry({DEFAULT_MODEL: {"source": "old.gguf", "profile": "hy"}}, tmp_path)
    if legacy:
        (tmp_path / "data").mkdir(exist_ok=True)
        (tmp_path / "data/user-settings.json").write_text(json.dumps({"translation_model": DEFAULT_MODEL}), encoding="utf-8")
    config = load_settings(tmp_path)
    assert config["translation"]["_model_selection_explicit"] is (legacy or registered)
    save_settings(config, tmp_path)
    assert load_settings(tmp_path)["translation"]["_model_selection_explicit"] is (legacy or registered)
