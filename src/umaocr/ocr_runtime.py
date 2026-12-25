"""Shared OCR assembly, validation and cleanup, independent of execution backend."""

import argparse
import logging
from types import SimpleNamespace

import numpy as np

LOG = logging.getLogger(__name__)


def validate_ctc_output(outputs, characters):
    if not outputs or outputs[0].ndim != 3 or outputs[0].shape[-1] != len(characters):
        raise ValueError("OCR 字典类别不匹配或识别输出格式无效")


def assemble_model(files, options, session_class):
    from onnxocr.predict_det import TextDetector
    from onnxocr.predict_rec import TextRecognizer
    from onnxocr.utils import infer_args

    class Detector(TextDetector, session_class):
        pass

    class Recognizer(TextRecognizer, session_class):
        def run(self, *args, **kwargs):
            outputs = super().run(*args, **kwargs)
            # Exercise actual dynamic shapes at startup, before CTC decoding.
            validate_ctc_output(outputs, self.postprocess_op.character)
            return outputs

    parser = infer_args()
    params = argparse.Namespace(**{a.dest: a.default for a in parser._actions})
    params.__dict__.update(
        use_openvino=False, use_npu=False, use_angle_cls=False,
        det_model_dir=str(files["detection"]),
        rec_model_dir=str(files["recognition"]),
        rec_char_dict_path=str(files["dictionary"]),
        rec_image_shape="3, 48, 320", drop_score=0.0,
        det_limit_side_len=options.get("det_limit_side_len", 960),
        rec_batch_num=options.get("rec_batch_num", 6),
    )
    for key in ("det_db_thresh", "det_db_box_thresh", "det_db_unclip_ratio"):
        if key in options:
            setattr(params, key, options[key])
    detector, recognizer = Detector(params), Recognizer(params)
    detector.postprocess_op.max_candidates = options.get("det_db_max_candidates", 1000)
    # Exercise both model graphs, including dynamic recognition shapes.
    import cv2

    frame = np.full((96, 320, 3), 255, np.uint8)
    cv2.putText(frame, "Uma 123", (8, 65), cv2.FONT_HERSHEY_SIMPLEX, 1.3,
                (22, 64, 121), 2, cv2.LINE_AA)
    detector(frame)
    recognizer([frame[15:75, 5:210], frame[20:70, 5:100]])
    LOG.info("OCR detection/recognition warmed")
    return SimpleNamespace(text_detector=detector, text_recognizer=recognizer)
