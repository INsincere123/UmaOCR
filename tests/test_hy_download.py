import hashlib
import importlib.util

import httpx
import pytest

from umaocr import model_download
from umaocr.core import ROOT


@pytest.mark.parametrize("valid", [True, False])
def test_resumed_download_checks_range_size_and_sha_before_publishing(tmp_path, monkeypatch, valid):
    spec = importlib.util.spec_from_file_location("hy_download", ROOT / "scripts/download_hy_model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    payload = b"GGUFabcdef"
    # The CLI now delegates to the shared, GGUF-aware downloader.
    monkeypatch.setattr(model_download, "SIZE", len(payload))
    monkeypatch.setattr(model_download, "BUILTIN_SHA256", hashlib.sha256(payload).hexdigest())
    path = tmp_path / "model.gguf"
    partial = path.with_suffix(".gguf.part")
    partial.write_bytes(payload[:4])

    def request(request):
        assert request.headers["range"] == "bytes=4-"
        return httpx.Response(206, headers={"content-range": "bytes 4-9/10"}, content=payload[4:] if valid else b"badbad")

    client = httpx.Client
    monkeypatch.setattr(module.httpx, "Client", lambda **kwargs: client(**kwargs, transport=httpx.MockTransport(request)))
    if valid:
        module.download(path)
        assert path.read_bytes() == payload and not partial.exists()
    else:
        with pytest.raises(ValueError, match="SHA-256"):
            module.download(path)
        assert not path.exists() and partial.exists()


@pytest.mark.parametrize("resume", [False, True])
def test_progress_uses_mb_and_interval_speed_without_counting_resumed_bytes(tmp_path, monkeypatch, resume):
    offset = 400_000 if resume else 0
    payload = b"GGUF" + b"x" * (offset + 1_800_000 - 4)
    monkeypatch.setattr(model_download, "SIZE", len(payload))
    monkeypatch.setattr(model_download, "BUILTIN_SHA256", hashlib.sha256(payload).hexdigest())
    clock = [0.0]
    monkeypatch.setattr(model_download.time, "monotonic", lambda: clock[0])
    path = tmp_path / "model.gguf"
    if resume:
        path.with_suffix(".gguf.part").write_bytes(payload[:offset])

    class Stream(httpx.SyncByteStream):
        def __iter__(self):
            clock[0] += 1
            yield payload[offset:offset + 600_000]
            clock[0] += 1
            yield payload[offset + 600_000:]

    def handle(request):
        assert request.headers["range"] == f"bytes={offset}-"
        headers = {"content-range": f"bytes {offset}-{len(payload) - 1}/{len(payload)}"}
        return httpx.Response(206, headers=headers, stream=Stream())

    progress = []
    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        model_download.download(path, client=client, progress=progress.append)
    updates = [text for text in progress if text.startswith("下载模型 ")]
    assert updates[0].endswith("0.0 kB/s")
    assert f"{(offset + 600_000) / len(payload):.1%} · {(offset + 600_000) / 1_000_000:.1f} / {len(payload) / 1_000_000:.1f} MB · 600.0 kB/s" in updates[1]
    assert "100.0%" in updates[2] and updates[2].endswith("1.20 MB/s")
    assert path.read_bytes() == payload
