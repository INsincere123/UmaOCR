import sys
from types import SimpleNamespace

import numpy as np

from umaocr.ocr import OnnxAdapter


def test_onnx_rgb_ordering_low_confidence_and_device(tmp_path, monkeypatch):
    captured = {}

    def build(files, options, device, threads):
        captured.update(device=device, threads=threads)

        def detect(frame):
            assert frame[0, 0].tolist() == [30, 20, 10]
            assert frame.flags.c_contiguous
            return np.array([
                [[2, 4], [20, 4], [20, 14], [2, 14]],
                [[30, 2], [50, 2], [50, 12], [30, 12]],
                [[0, 30], [50, 30], [50, 40], [0, 40]],
            ])

        return SimpleNamespace(text_detector=detect,
                               text_recognizer=lambda crops: [
                                   ("左", 0.99), ("右", 0.2), ("次の行", 0.9)])


    monkeypatch.setitem(
        sys.modules, "onnxocr.onnx_paddleocr", SimpleNamespace(ONNXPaddleOcr=None)
    )
    monkeypatch.setattr("umaocr.ort_runtime.build_model", build)
    monkeypatch.setitem(sys.modules, "onnxocr.predict_system",
                        SimpleNamespace(sorted_boxes=lambda boxes: boxes))
    monkeypatch.setitem(sys.modules, "onnxocr.utils",
                        SimpleNamespace(get_rotate_crop_image=lambda img, box: img))
    monkeypatch.setattr("umaocr.ocr_models.resolve_models", lambda *args: ({}, {}, {}))
    model = OnnxAdapter({"onnxruntime_device": "CPU"})
    lines = model.recognize(np.array([[[10, 20, 30]]], dtype=np.uint8))
    assert [line.text for line in lines] == ["左", "右", "次の行"]
    assert (
        lines[1].confidence == 0.2
    )  # The engine, not the backend, decides whether to translate.
    assert lines[0].box == (2, 4, 20, 14)
    assert captured == {"device": "CPU", "threads": 4}

def test_split_detection_recognition_preserve_rgb_mapping_and_empty_regions(
    monkeypatch,
):
    detector_boxes = np.array(
        [[[20, 10], [80, 10], [80, 30], [20, 30]]], dtype=np.float32
    )

    def detect(bgr):
        assert bgr[0, 0].tolist() == [30, 20, 10]
        return detector_boxes

    def crop(bgr, polygon):
        assert polygon.shape == (4, 2)
        return bgr[10:30, 20:80]

    def recognize(crops):
        assert len(crops) == 1 and crops[0][0, 0].tolist() == [30, 20, 10]
        return [("確認", 0.99)]

    monkeypatch.setitem(
        sys.modules,
        "onnxocr.predict_system",
        SimpleNamespace(sorted_boxes=lambda boxes: boxes),
    )
    monkeypatch.setitem(
        sys.modules, "onnxocr.utils", SimpleNamespace(get_rotate_crop_image=crop)
    )
    adapter = OnnxAdapter.__new__(OnnxAdapter)
    adapter.model = SimpleNamespace(text_detector=detect, text_recognizer=recognize)
    frame = np.full((50, 100, 3), [10, 20, 30], dtype=np.uint8)
    adapter.detection_calls = adapter.recognition_calls = 0
    assert adapter.recognize(frame)[0].box == (20, 10, 80, 30)
    adapter.model.text_detector = lambda bgr: []
    assert adapter.recognize(frame) == []
    assert (adapter.detection_calls, adapter.recognition_calls) == (2, 1)


def test_balanced_retries_only_weak_lines_in_one_batch(monkeypatch):
    boxes = np.array([[[0, y], [60, y], [60, y+15], [0, y+15]]
                      for y in (0, 20, 40, 60)], dtype=np.float32)
    batches = []

    def recognize(crops):
        batches.append(len(crops))
        assert all(crop.size for crop in crops)
        if len(batches) == 1:
            return [("確定", .98), ("弱い", .59), ("誤読", .39), ("味", .48)]
        return [("弱い", .7), ("弱い", .6), ("", 0),
                ("正解", .85), ("正解", .8), ("別物", .4)]

    monkeypatch.setitem(sys.modules, "onnxocr.utils", SimpleNamespace(
        get_rotate_crop_image=lambda image, box: image[:15, :60]))
    adapter = OnnxAdapter.__new__(OnnxAdapter)
    adapter.model = SimpleNamespace(text_detector=lambda _: boxes, text_recognizer=recognize)
    adapter.detection_calls = adapter.recognition_calls = 0
    lines = adapter.recognize(np.full((80, 80, 3), 220, np.uint8))
    assert batches == [4, 6]
    assert (adapter.detection_calls, adapter.recognition_calls) == (1, 2)
    assert [(line.text, line.confidence) for line in lines] == [
        ("確定", .98), ("弱い", .7), ("正解", .85), ("味", .48)]


def test_conflicting_readings_numbers_and_negation_never_win_by_score():
    from umaocr.ocr_confidence import choose_reading

    for text, other in [("速度10", "速度20"), ("上がらない", "上がる"), ("味", "大")]:
        assert choose_reading((text, .58), [(other, .99)] * 3, .65) == ((text, .58), False)
    original = ("マ为白ン上", .4)
    assert choose_reading(original, [("アカウント", .81), ("マカウント", .82)], .65) == (original, False)
    assert choose_reading(("体力回復", .60), [("体力回復", .61)], .65)[1]
