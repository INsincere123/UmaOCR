import logging
from collections import Counter
from importlib import metadata
from pathlib import Path

import numpy as np

from .core import TextLine, normalize
from .menu_ocr import read_panel, refine_menu
from .ocr_confidence import choose_reading, variants

LOG = logging.getLogger(__name__)


def sorted_lines(items, supported=()):
    lines = []
    for index, (text, score, polygon) in enumerate(items):
        text = normalize(text)
        if not text:
            continue
        points = np.asarray(polygon)
        left, top = points.min(axis=0)
        right, bottom = points.max(axis=0)
        lines.append(
            TextLine(text, float(score), (int(left), int(top), int(right), int(bottom)),
                     index in supported)
        )
    groups = []
    for line in sorted(lines, key=lambda item: (item.box[1], item.box[0])):
        if groups and abs(line.box[1] - groups[-1][0].box[1]) <= max(
            5, (line.box[3] - line.box[1]) * 0.4
        ):
            groups[-1].append(line)
        else:
            groups.append([line])
    return [
        line for group in groups for line in sorted(group, key=lambda item: item.box[0])
    ]


def create_ocr(settings):
    return OnnxAdapter(settings)


class OnnxAdapter:
    """Reuse upstream image operators, with project-owned execution sessions."""
    def __init__(self, settings):
        from importlib.util import find_spec

        if find_spec("onnxocr") is None:
            raise RuntimeError("ONNX OCR 依赖缺失，请运行 Prepare-Environment.bat")
        from .ocr_models import resolve_models

        self.model_files, options, self.model_info = resolve_models(settings)
        self.threshold = settings.get("confidence", .65)
        self.cpu_threads = int(settings.get("cpu_threads", 4))
        self.options = dict(options)
        self.device = settings.get("onnxruntime_device", "GPU").upper()
        if self.device not in ("GPU", "CPU"):
            raise ValueError("OCR 设备须为 GPU 或 CPU")
        self.requested_device = self.device
        self.fallback_reason = ""
        self.detection_calls = self.recognition_calls = 0
        try:
            self.model = self._build_runtime(self.device)
        except Exception as error:
            if self.device != "GPU":
                raise
            self._fallback(error)

    def _build_runtime(self, device):
        from .ort_runtime import build_model
        return build_model(self.model_files, self.options, device, self.cpu_threads)

    def _fallback(self, error):
        self.fallback_reason = f"ONNX Runtime CUDA 失败，已回退 CPU：{error}"
        LOG.warning(self.fallback_reason)
        self.close()
        self.device = "CPU"  # Never retry GPU in this adapter's lifetime.
        self.model = self._build_runtime("CPU")

    def _call(self, operation):
        try:
            return operation()
        except Exception as error:
            if self.device != "GPU":
                raise
            self._fallback(error)
            return operation()

    def close(self):
        self.model = None

    def _retry_lines(self, bgr, boxes, crops, results):
        # One bounded recognition pass, no second detection or frame capture.
        threshold = getattr(self, "threshold", .65)
        weak = [i for i, (text, score) in enumerate(results)
                if .25 <= score < threshold and len(text.strip()) >= 2 and crops[i].size <= 600_000]
        if not weak:
            return set()
        indices = sorted(weak, key=lambda i: results[i][1], reverse=True)[:24]
        inputs = [image for i in indices for image in variants(bgr, boxes[i], crops[i])]
        self.recognition_calls += 1
        readings = self.model.text_recognizer(inputs)
        if len(readings) != len(inputs):
            raise RuntimeError("OCR 局部重识别结果数量不一致")
        supported = set()
        for offset, index in enumerate(indices):
            start = offset * 3
            results[index], agrees = choose_reading(
                results[index], readings[start:start + 3], threshold
            )
            if agrees:
                supported.add(index)
        return supported

    def recognize(self, image, *, panel_only=False):
        """Retry the entire frame on CPU if either GPU stage fails."""
        from onnxocr.utils import get_rotate_crop_image

        bgr = np.ascontiguousarray(image[:, :, ::-1])

        def recognize_menu(inputs):
            self.recognition_calls += 1
            return self.model.text_recognizer(inputs)

        def read(bgr):
            self.detection_calls += 1
            boxes = self.model.text_detector(bgr)
            if boxes is None or not len(boxes):
                return []
            crops = [get_rotate_crop_image(bgr, box.copy()) for box in boxes]
            self.recognition_calls += 1
            results = list(self.model.text_recognizer(crops))
            if len(results) != len(boxes):
                raise RuntimeError("OCR 识别结果数量与检测框数量不一致")
            supported = self._retry_lines(bgr, boxes, crops, results)
            lines = sorted_lines(
                ((text, score, box) for box, (text, score) in zip(boxes, results)),
                supported,
            )

            return refine_menu(lines, bgr, recognize_menu, partial=panel_only)

        if panel_only:
            return self._call(lambda: read_panel(bgr, read, recognize_menu))
        return self._call(lambda: read(bgr))

    def recognize_panel(self, image):
        return self.recognize(image, panel_only=True)

    def runtime_info(self):
        predictors = (self.model.text_detector, self.model.text_recognizer)
        try:
            runtime_version = metadata.version("onnxruntime-gpu")
        except metadata.PackageNotFoundError:
            runtime_version = metadata.version("onnxruntime")
        devices = [predictor.session.get_providers() for predictor in predictors]
        threading = {
            "intra_op_threads": self.cpu_threads,
            "inter_op_threads": 1,
            "spinning": False,
        }
        return {
            "package": metadata.version("onnxocr-ppocrv5"),
            "model_info": self.model_info,
            "runtime": runtime_version,
            "devices": devices,
            "requested_device": self.requested_device,
            "actual_device": self.device,
            "fallback_reason": self.fallback_reason,
            "inference_calls_excluding_startup": {
                "detection": self.detection_calls, "recognition": self.recognition_calls,
            },
            "thread_policy": threading,
            "models": {name: str(path) for name, path in self.model_files.items()},
        }

    def profiling_report(self):
        """Diagnostic-only proof of actual CUDA compute, not provider discovery."""
        import json

        if not self.options.get("profile_dir"):
            raise RuntimeError("请先配置 ONNX Runtime profile_dir")
        reports = []
        for name, predictor in (("detection", self.model.text_detector),
                                ("recognition", self.model.text_recognizer)):
            path = predictor.session.end_profiling()
            events = json.loads(Path(path).read_text(encoding="utf-8"))
            nodes = [event.get("args", {}) for event in events
                     if event.get("cat") == "Node" and event.get("args", {}).get("provider")]
            providers = Counter(node["provider"] for node in nodes)
            compute = Counter(node.get("op_name", "") for node in nodes
                              if node["provider"] == "CUDAExecutionProvider"
                              and node.get("op_name") in
                              ("Conv", "FusedConv", "MatMul", "Gemm", "LSTM"))
            reports.append({"model": name, "path": path, "providers": dict(providers),
                            "cuda_compute_ops": dict(compute), "verified": bool(compute)})
        return reports
