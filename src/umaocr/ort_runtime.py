"""Explicit CUDA/CPU sessions, with no silent provider fallback."""

from pathlib import Path


def build_model(files, options, device, threads):
    import onnxruntime as ort
    from onnxocr.predict_base import PredictBase

    from .ocr_runtime import assemble_model

    if device == "GPU":
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError("CUDAExecutionProvider 不可用，请恢复项目 GPU OCR 环境")
        # DLLs are installed inside this venv, without a system CUDA Toolkit.
        ort.preload_dlls(directory="")
    providers = ([('CUDAExecutionProvider', {
        "device_id": 0, "cudnn_conv_algo_search": "HEURISTIC",
        "do_copy_in_default_stream": True,
    }), "CPUExecutionProvider"] if device == "GPU" else ["CPUExecutionProvider"])

    class Session(PredictBase):
        def __init__(self, model_dir, *args, **kwargs):
            self.is_openvino = False
            settings = ort.SessionOptions()
            settings.intra_op_num_threads = threads
            settings.inter_op_num_threads = 1
            settings.add_session_config_entry("session.intra_op.allow_spinning", "0")
            settings.add_session_config_entry("session.inter_op.allow_spinning", "0")
            if options.get("profile_dir"):
                folder = Path(options["profile_dir"])
                folder.mkdir(parents=True, exist_ok=True)
                settings.enable_profiling = True
                settings.profile_file_prefix = str(folder / Path(model_dir).parent.name)
            self.session = ort.InferenceSession(str(model_dir), sess_options=settings,
                                               providers=providers)
            self.session.disable_fallback()
            if device == "GPU" and "CUDAExecutionProvider" not in self.session.get_providers():
                raise RuntimeError("CUDA 会话创建失败，运行时仅返回 CPU provider")

    return assemble_model(files, options, Session)
