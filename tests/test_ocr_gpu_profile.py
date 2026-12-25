from types import SimpleNamespace

import pytest

from umaocr.ocr import OnnxAdapter


def make_adapter():
    adapter = OnnxAdapter.__new__(OnnxAdapter)
    adapter.backend, adapter.device = "onnxruntime", "GPU"
    adapter.requested_device = "GPU"
    adapter.fallback_reason = ""
    adapter.model = SimpleNamespace()
    return adapter


def test_runtime_gpu_failure_rebuilds_once_and_preserves_error(monkeypatch):
    adapter = make_adapter()
    builds = []
    cpu = SimpleNamespace()
    monkeypatch.setattr(adapter, "_build_runtime",
                        lambda device: builds.append(device) or cpu)

    def run():
        if adapter.device == "GPU":
            raise RuntimeError("kernel failed")
        return "result"

    assert adapter._call(run) == "result"
    assert adapter._call(run) == "result"
    assert builds == ["CPU"] and adapter.model is cpu
    assert "kernel failed" in adapter.fallback_reason


def test_cpu_failure_is_not_retried():
    adapter = make_adapter()
    adapter.device = "CPU"
    with pytest.raises(RuntimeError, match="cpu failed"):
        adapter._call(lambda: (_ for _ in ()).throw(RuntimeError("cpu failed")))


def test_gpu_initialization_failure_falls_back_for_both_models(monkeypatch, tmp_path):

    monkeypatch.setattr("umaocr.ocr_models.resolve_models", lambda *args: ({}, {}, {}))
    compiled = []

    def build(files, options, device, threads):
        compiled.append(device)
        if device == "GPU":
            raise RuntimeError("recognition warmup failed")
        return SimpleNamespace(text_detector="cpu-det", text_recognizer="cpu-rec")

    monkeypatch.setattr("umaocr.ort_runtime.build_model", build)
    adapter = OnnxAdapter({})
    assert compiled == ["GPU", "CPU"]
    assert adapter.device == "CPU" and adapter.model.text_recognizer == "cpu-rec"
    assert "recognition warmup failed" in adapter.fallback_reason


def test_cuda_sessions_check_actual_provider_and_disable_silent_fallback(monkeypatch):
    import sys

    from umaocr.ort_runtime import build_model

    sessions, preloaded = [], []

    class Options:
        def add_session_config_entry(self, *args):
            pass

    class Session:
        def __init__(self, path, sess_options, providers):
            self.disabled = False
            sessions.append(self)
            assert providers[0][0] == "CUDAExecutionProvider"
            assert sess_options.intra_op_num_threads == 4

        def disable_fallback(self):
            self.disabled = True

        def get_providers(self):
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]

    def assemble(files, options, session_class):
        return [session_class(name) for name in ("det", "rec")]

    ort = SimpleNamespace(SessionOptions=Options, InferenceSession=Session,
                          get_available_providers=lambda: ["CUDAExecutionProvider"],
                          preload_dlls=lambda **kwargs: preloaded.append(kwargs))
    monkeypatch.setitem(sys.modules, "onnxruntime", ort)
    # The installed upstream base provides run/input/output methods; init never runs.
    monkeypatch.setattr("umaocr.ocr_runtime.assemble_model", assemble)
    monkeypatch.setitem(sys.modules, "umaocr.ov_runtime", None)
    build_model({}, {}, "GPU", 4)
    assert len(sessions) == 2 and all(s.disabled for s in sessions)
    assert preloaded == [{"directory": ""}]
    monkeypatch.setattr(Session, "get_providers", lambda self: ["CPUExecutionProvider"])
    with pytest.raises(RuntimeError, match="仅返回 CPU"):
        build_model({}, {}, "GPU", 4)


def test_cuda_profiling_requires_compute_nodes_not_just_copy(tmp_path):
    import json

    adapter = make_adapter()
    adapter.options = {"profile_dir": str(tmp_path)}
    path = tmp_path / "profile.json"
    path.write_text(json.dumps([
        {"cat": "Node", "args": {"provider": "CUDAExecutionProvider", "op_name": "Memcpy"}},
        {"cat": "Node", "args": {"provider": "CPUExecutionProvider", "op_name": "Shape"}},
    ]), encoding="utf-8")
    predictor = SimpleNamespace(session=SimpleNamespace(end_profiling=lambda: str(path)))
    adapter.model = SimpleNamespace(text_detector=predictor, text_recognizer=predictor)
    assert not any(r["verified"] for r in adapter.profiling_report())
    path.write_text(json.dumps([
        {"cat": "Node", "args": {"provider": "CUDAExecutionProvider", "op_name": "Conv"}},
    ]), encoding="utf-8")
    assert all(r["verified"] for r in adapter.profiling_report())
