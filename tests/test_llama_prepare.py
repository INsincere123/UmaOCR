import hashlib
import json
import zipfile

import httpx
import pytest

from scripts import prepare_llama_runtime


@pytest.mark.parametrize("damage", ["hash", "traversal", "none"])
@pytest.mark.parametrize("source", ["huggingface", "modelscope"])
@pytest.mark.parametrize("cached", [True, False])
def test_runtime_archive_verified_before_extraction_and_keeps_licenses(tmp_path, monkeypatch, damage, source, cached):
    cache = tmp_path / ".downloads/llama.cpp"
    cache.mkdir(parents=True)
    archive = cache / "runtime.zip"
    with zipfile.ZipFile(archive, "w") as output:
        output.writestr("../../../outside.dll" if damage == "traversal" else "llama-server.exe", b"fixture")
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    payload = archive.read_bytes()
    if not cached:
        archive.unlink()
    monkeypatch.setenv("UMAOCR_SETUP_SOURCE", source)
    (tmp_path / "config").mkdir()
    (tmp_path / "config/llama-runtime.json").write_text(json.dumps({"version": "b11609",
        "license_sha256": hashlib.sha256(b"license fixture").hexdigest(), "assets": [
        {"name": "runtime.zip", "target": "cpu", "sha256": "wrong" if damage == "hash" else digest}]}))

    def respond(request):
        url = str(request.url)
        if request.url.host != "docs.nvidia.com":
            prefix = "https://ghproxy.net/" if source == "modelscope" else ""
            assert url.startswith(prefix + ("https://github.com/" if url.endswith(".zip") else "https://raw.githubusercontent.com/"))
        return httpx.Response(200, content=payload if url.endswith(".zip") else b"license fixture")

    client_type = httpx.Client
    monkeypatch.setattr(prepare_llama_runtime.httpx, "Client",
                        lambda **kwargs: client_type(**kwargs, transport=httpx.MockTransport(respond)))
    if damage != "none":
        with pytest.raises(ValueError, match="SHA-256" if damage == "hash" else "Unsafe"):
            prepare_llama_runtime.prepare(tmp_path)
        assert not (tmp_path / "runtime/llama.cpp/cpu/llama-server.exe").exists()
        assert not (tmp_path / "outside.dll").exists()
    else:
        prepare_llama_runtime.prepare(tmp_path)
        provenance = json.loads((tmp_path / "runtime/llama.cpp/provenance.json").read_text())
        assert provenance["assets"][0]["sha256"] == digest
        assert (tmp_path / "runtime/llama.cpp/licenses/llama.cpp-LICENSE").exists()
        assert (tmp_path / "runtime/llama.cpp/licenses/NVIDIA-CUDA-EULA.html").exists()
