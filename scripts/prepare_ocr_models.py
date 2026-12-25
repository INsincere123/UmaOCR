"""Explicitly download and verify PP-OCRv6 Small ONNX assets."""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from umaocr.ocr_models import prepare_models

if __name__ == "__main__":
    prepare_models(modelscope=os.getenv("UMAOCR_SETUP_SOURCE") == "modelscope")
