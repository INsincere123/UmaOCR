import hashlib
import json
import shutil
from types import SimpleNamespace

import pytest

from scripts import setup_environment as setup


@pytest.mark.parametrize("mirror", [True, False])
def test_sources_and_skip(tmp_path, mirror):
    for name in ("src/umaocr/ocr_models.json", "config/llama-runtime.json"):
        path = tmp_path / name
        path.parent.mkdir(parents=True)
        shutil.copyfile(setup.ROOT / name, path)
    source = "modelscope" if mirror else "huggingface"
    ocr, runtime = setup.resources(tmp_path, source, True)
    assert not runtime and ocr
    assert all(".models" in path.parts for path, _, _ in ocr)
    jobs, runtime = setup.resources(tmp_path, source, False)
    assert runtime and len(jobs) == len(ocr) + 4
    for path, url, _ in jobs:
        if path.suffix == ".zip":
            assert url.startswith("https://ghproxy.net/") == mirror
        else:
            assert url.startswith(
                "https://modelscope.cn/" if mirror else "https://huggingface.co/"
            )


def test_runtime_reuse_requires_valid_files(tmp_path):
    folder = tmp_path / "runtime/llama.cpp"
    digest = hashlib.sha256(b"valid").hexdigest()
    record = {"assets": [], "version": "test", "license_sha256": digest}
    files = [
        "cpu/llama-server.exe",
        "cuda/llama-server.exe",
        "licenses/llama.cpp-LICENSE",
        "licenses/NVIDIA-CUDA-EULA.html",
    ]
    for name in files:
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"valid")
    (folder / "provenance.json").write_text(
        json.dumps(dict(record, files=dict.fromkeys(files, digest)))
    )
    assert setup.installed(tmp_path, record)
    path.write_bytes(b"broken")
    assert not setup.installed(tmp_path, record)


def test_retry_reuses_partial_and_checks_digest(tmp_path, monkeypatch):
    target = tmp_path / "file.zip"
    digest = hashlib.sha256(b"valid").hexdigest()
    monkeypatch.setattr(setup, "ROOT", tmp_path)
    monkeypatch.setattr(
        setup,
        "resources",
        lambda *_: ([(target, "https://example.invalid/file", digest)], False),
    )
    calls = []

    def run(command, **kwargs):
        calls.append(command.copy())
        part = tmp_path / ".downloads/setup" / (digest[:12] + "-file.zip")
        if len(calls) == 1:
            part.write_bytes(b"val")
            return SimpleNamespace(returncode=5)
        assert part.read_bytes() == b"val"
        part.write_bytes(b"valid")

    monkeypatch.setattr(setup.subprocess, "run", run)
    args = SimpleNamespace(aria="aria2c", skip_translation=True)
    setup.fetch(args, "modelscope")
    setup.fetch(args, "modelscope")
    assert len(calls) == 2
    assert "-x16" in calls[0] and "-x1" in calls[1] and "-c" in calls[1]
    assert target.read_bytes() == b"valid"
