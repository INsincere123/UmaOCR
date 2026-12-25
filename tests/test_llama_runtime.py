import json
import threading

import httpx
import pytest

from umaocr import translation
from umaocr.core import load_settings
from umaocr.model_import import LocalModelImporter
from umaocr.translation import LlamaAdapter


def adapter_fixture(tmp_path, monkeypatch, *, failure=None, collision=False, cancel=False):
    source = tmp_path / "中文 权重.gguf"
    source.write_bytes(b"GGUFfixture")
    name, _ = LocalModelImporter(root=tmp_path).run(source)
    for device in ("cuda", "cpu"):
        runtime = tmp_path / "runtime/llama.cpp" / device
        runtime.mkdir(parents=True)
        (runtime / "llama-server.exe").touch()
    processes = []

    class Process:
        def __init__(self, args, *, cwd, log, env):
            self.pid = len(processes) + 1
            self.device = cwd.name
            self.args, self.env, self.closed = args, env, False
            self.failed = failure is not None and self.device == "cuda"
            log.write((failure if self.failed else "offloaded 33/33 layers" if self.device == "cuda" else "CPU").encode())
            log.flush()
            processes.append(self)

        def poll(self):
            return 1 if self.failed or self.closed else None

        def close(self):
            self.closed = True

    monkeypatch.setattr(translation, "OwnedProcess", Process)
    settings = {**load_settings()["translation"], "root": tmp_path, "registry_root": str(tmp_path), "runtime_root": tmp_path, "model": name}
    adapter = None

    def request(request):
        assert request.headers["authorization"].startswith("Bearer ")
        if cancel:
            adapter.stop_event.set()
            return httpx.Response(503)
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "outsider" if collision and len(processes) == 1 else adapter.alias}]})
        assert request.url.path == "/v1/chat/completions"
        payload = json.loads(request.content)
        assert payload["model"] == adapter.alias and payload["stream"] is False
        return httpx.Response(200, json={"choices": [{"message": {"content": "你好"}, "finish_reason": "stop"}]})

    adapter = LlamaAdapter(settings, transport=httpx.MockTransport(request))
    return adapter, processes


def test_private_start_alias_device_and_close(tmp_path, monkeypatch):
    monkeypatch.setenv("LLAMA_ARG_MODEL", "unrelated.gguf")
    adapter, processes = adapter_fixture(tmp_path, monkeypatch)
    try:
        assert len(adapter.connect()) == 64
        assert adapter.info["device"] == "GPU"
        assert adapter.translate("こんにちは") == "你好"
        process = processes[0]
        assert process.args[process.args.index("-m") + 1] == tmp_path / "中文 权重.gguf"
        assert "LLAMA_ARG_MODEL" not in process.env
        assert process.args[process.args.index("--host") + 1] == "127.0.0.1"
        assert process.args[process.args.index("--reasoning") + 1] == "off"
    finally:
        adapter.close()
    assert all(item.closed for item in processes)


@pytest.mark.parametrize("device,expected", [("auto", ["cuda", "cpu"]), ("GPU", ["cuda"])])
def test_gpu_failure_cpu_fallback_only_in_auto(tmp_path, monkeypatch, device, expected):
    adapter, processes = adapter_fixture(tmp_path, monkeypatch, failure="CUDA error: out of memory")
    adapter.settings["device"] = device
    try:
        if device == "GPU":
            with pytest.raises(RuntimeError, match="CUDA error"):
                adapter.connect()
        else:
            adapter.connect()
            assert adapter.info["device"] == "CPU" and adapter.info["fallback_reason"]
    finally:
        adapter.close()
    assert [item.device for item in processes] == expected
    assert all(item.closed for item in processes)


def test_unsupported_architecture_never_silently_cpu_fallback(tmp_path, monkeypatch):
    adapter, processes = adapter_fixture(tmp_path, monkeypatch, failure="unknown model architecture")
    try:
        with pytest.raises(RuntimeError, match="architecture"):
            adapter.connect()
    finally:
        adapter.close()
    assert len(processes) == 1 and processes[0].closed


def test_wrong_alias_retries_new_owned_process_without_reusing_listener(tmp_path, monkeypatch):
    adapter, processes = adapter_fixture(tmp_path, monkeypatch, collision=True)
    try:
        adapter.connect()
        assert len(processes) == 2 and processes[0].closed and not processes[1].closed
    finally:
        adapter.close()


def test_cancel_while_loading_closes_child(tmp_path, monkeypatch):
    adapter, processes = adapter_fixture(tmp_path, monkeypatch, cancel=True)
    try:
        with pytest.raises(RuntimeError, match="取消"):
            adapter.connect()
    finally:
        adapter.close()
    assert len(processes) == 1 and processes[0].closed


@pytest.mark.parametrize("content,reason", [("", "stop"), ("译文", "length"), ("<think>思考</think>", "stop"), (None, "stop")])
def test_rejects_empty_truncated_or_thought_only_output(content, reason):
    adapter = LlamaAdapter(load_settings()["translation"], transport=httpx.MockTransport(
        lambda request: httpx.Response(200, json={"choices": [{"message": {"content": content, "reasoning_content": "hidden"}, "finish_reason": reason}]})))
    try:
        with pytest.raises(RuntimeError):
            adapter.translate("テスト")
    finally:
        adapter.close()


def test_cancel_during_prewarm_does_not_report_ready():
    started, release = threading.Event(), threading.Event()

    def request(request):
        started.set()
        assert release.wait(3)
        return httpx.Response(200, json={"choices": [{}]})

    adapter = LlamaAdapter(load_settings()["translation"], transport=httpx.MockTransport(request))
    errors = []

    def run():
        try:
            adapter.prewarm()
        except RuntimeError as error:
            errors.append(str(error))

    worker = threading.Thread(target=run)
    worker.start()
    assert started.wait(2)
    adapter.cancel_startup()
    release.set()
    worker.join(3)
    adapter.close()
    assert errors and not worker.is_alive()


@pytest.mark.parametrize("model,temperature", [("hy-mt2:1.8b-q8_0", 0.7), ("gguf:other", 0)])
def test_request_maps_sampling_without_legacy_api_options(model, temperature):
    def request(request):
        payload = json.loads(request.content)
        assert payload["max_tokens"] == 512 and payload["temperature"] == temperature
        assert "options" not in payload and "num_ctx" not in payload and "keep_alive" not in payload
        if temperature == 0:
            assert "top_p" not in payload and "top_k" not in payload and "repeat_penalty" not in payload
        else:
            assert payload["top_p"] == 0.6 and payload["top_k"] == 20 and payload["repeat_penalty"] == 1.05
        return httpx.Response(200, json={"choices": [{"message": {"content": "你好", "reasoning_content": "不显示的思考"}, "finish_reason": "stop"}]})

    settings = {**load_settings()["translation"], "model": model, "temperature": 0}
    adapter = LlamaAdapter(settings, transport=httpx.MockTransport(request))
    try:
        assert adapter.translate("こんにちは") == "你好"
    finally:
        adapter.close()


@pytest.mark.parametrize("name", ["hy-mt2:1.8b-q4_k_m", "hy-mt2:1.8b-q6_k", "hy-mt2:1.8b-q8_0",
                                  "hy-mt2:7b-q4_k_m", "hy-mt2:7b-q6_k", "hy-mt2:7b-q8_0"])
def test_builtin_tier_loads_its_path_on_selected_gpu(tmp_path, monkeypatch, name):
    import hashlib
    from dataclasses import replace

    from umaocr.builtin_models import BUILTINS

    adapter, processes = adapter_fixture(tmp_path, monkeypatch)
    data = b"GGUF" + name.encode()
    spec = replace(BUILTINS[name], sha256=hashlib.sha256(data).hexdigest())
    monkeypatch.setitem(BUILTINS, name, spec)
    path = tmp_path / spec.path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    adapter.settings.update(model=name, gpu_uuid="GPU-selected")
    try:
        assert adapter.connect() == spec.sha256
        assert processes[0].args[processes[0].args.index("-m") + 1] == path.resolve()
        assert processes[0].env["CUDA_VISIBLE_DEVICES"] == "GPU-selected"
        assert adapter.translate("こんにちは") == "你好"
    finally:
        adapter.close()
    assert all(item.closed for item in processes)


def test_selected_gpu_not_forced_into_cpu_fallback(tmp_path, monkeypatch):
    adapter, processes = adapter_fixture(tmp_path, monkeypatch, failure="CUDA error: out of memory")
    adapter.settings["gpu_uuid"] = "GPU-selected"
    try:
        adapter.connect()
        assert processes[0].env["CUDA_VISIBLE_DEVICES"] == "GPU-selected"
        assert processes[1].device == "cpu"
    finally:
        adapter.close()
